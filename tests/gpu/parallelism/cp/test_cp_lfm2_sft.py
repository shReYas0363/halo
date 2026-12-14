#!/usr/bin/env python
"""2-GPU end-to-end LFM2 / LFM2.5 packed SFT CP tests: CP=2 vs CP=1 parity (full FT, CP+EP, LoRA) and activation VRAM."""

from __future__ import annotations

import os

import torch
import torch.distributed as dist
from peft import LoraConfig, get_peft_model
from transformers.models.lfm2_moe import Lfm2MoeConfig, Lfm2MoeForCausalLM
from transformers.trainer_utils import enable_full_determinism

from halo.distributed.context_parallel.ulysses_model import UlyssesModel, _cu_seqlens_from_seq_idx
from halo.distributed.expert_parallel.moe_layer.layer import EPMoELayerBase
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.distributed.parallelism_config import ParallelismConfig
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.model_loading.parallel.peft_setup import apply_cp_adapter_trainability, verify_adapters_trainable
from halo.models.attention.selection import preferred_flash_impl
from halo.models.families.lfm2 import apply_fused_short_conv
from halo.models.introspection.unwrapping import plain_adapter_key, strip_cp_attention_level
from tests.common.ep_reference import sweep_ep_grads
from tests.common.harness import gpu_test_main, record_check
from tests.common.memory import cleanup_memory
from tests.common.numerics import cos_sim
from tests.common.rank_log import log

SEED = 1234
STEPS = 3
SEQ_LEN = 256
LR = 1e-3
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "out_proj", "in_proj"]


def _tiny_lfm2_moe_config(*, hidden_size: int = 256, num_heads: int = 4, num_kv_heads: int = 2, num_experts: int = 8):
    cfg = Lfm2MoeConfig(
        vocab_size=1024,
        hidden_size=hidden_size,
        intermediate_size=hidden_size,
        moe_intermediate_size=max(64, hidden_size // 4),
        num_hidden_layers=4,
        num_dense_layers=2,
        layer_types=["conv", "full_attention", "conv", "full_attention"],
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        num_experts=num_experts,
        num_experts_per_tok=2,
        use_expert_bias=True,
        norm_topk_prob=True,
        routed_scaling_factor=1.0,
        conv_L_cache=3,
        conv_bias=False,
        max_position_embeddings=4096,
        tie_word_embeddings=True,
        use_cache=False,
        router_aux_loss_coef=0.0,
        output_router_logits=False,
    )
    cfg._attn_implementation = preferred_flash_impl(allow_fa4=False)
    return cfg


def _build_base_model(config: Lfm2MoeConfig, base_state: dict[str, torch.Tensor], device: torch.device) -> Lfm2MoeForCausalLM:
    model = Lfm2MoeForCausalLM(config)
    model.load_state_dict({k: v.clone() for k, v in base_state.items()})
    return model.to(device=device, dtype=torch.bfloat16).train()


def _packed_batches(vocab_size: int, device: torch.device) -> list[dict]:
    """Three B=1, T=256 packed batches placing doc boundaries at the seam (128), before (127), and after (129)."""
    cuts_per_step = ([48, 128, 200], [127], [129])
    gen = torch.Generator(device=device).manual_seed(SEED + 99)
    batches = []
    for cuts in cuts_per_step:
        input_ids = torch.randint(2, vocab_size, (1, SEQ_LEN), generator=gen, device=device, dtype=torch.long)
        seq_idx = torch.zeros((1, SEQ_LEN), device=device, dtype=torch.int32)
        position_ids = torch.arange(SEQ_LEN, device=device, dtype=torch.long).unsqueeze(0)
        labels = input_ids.clone()
        labels[:, 0] = LABEL_IGNORE_INDEX
        prev = 0
        for doc_id, cut in enumerate(cuts, start=1):
            seq_idx[:, cut:] = doc_id
            position_ids[:, prev:cut] = torch.arange(cut - prev, device=device, dtype=torch.long)
            labels[:, cut] = LABEL_IGNORE_INDEX
            prev = cut
        position_ids[:, prev:] = torch.arange(SEQ_LEN - prev, device=device, dtype=torch.long)
        cu_seqlens, max_seqlen = _cu_seqlens_from_seq_idx(seq_idx)
        batches.append(
            {
                "input_ids": input_ids,
                "position_ids": position_ids,
                "labels": labels,
                "seq_idx": seq_idx,
                "cu_seq_lens_q": cu_seqlens,
                "cu_seq_lens_k": cu_seqlens,
                "max_length_q": max_seqlen,
                "max_length_k": max_seqlen,
            }
        )
    return batches


def _forward_cp1(model: Lfm2MoeForCausalLM, batch: dict) -> torch.Tensor:
    out = model(
        input_ids=batch["input_ids"],
        position_ids=batch["position_ids"],
        labels=batch["labels"],
        seq_idx=batch["seq_idx"],
        cu_seq_lens_q=batch["cu_seq_lens_q"],
        cu_seq_lens_k=batch["cu_seq_lens_k"],
        max_length_q=batch["max_length_q"],
        max_length_k=batch["max_length_k"],
        use_cache=False,
    )
    return out.loss


def _sync_cp_grads(model: torch.nn.Module, cp_group: dist.ProcessGroup) -> None:
    for param in model.parameters():
        if param.grad is not None:
            dist.all_reduce(param.grad, op=dist.ReduceOp.AVG, group=cp_group)


def _sync_ep_cp_grads(model: torch.nn.Module, ep_layers: list[EPMoELayerBase], cp_group: dist.ProcessGroup) -> None:
    sweep_ep_grads(model)
    ep_ids = {id(param) for layer in ep_layers for param in layer.parameters()}
    for param in model.parameters():
        if id(param) in ep_ids:
            continue
        has_grad = torch.tensor(int(param.grad is not None), device=param.device)
        dist.all_reduce(has_grad, op=dist.ReduceOp.MAX, group=cp_group)
        if has_grad.item() == 0:
            continue
        grad = param.grad.float() if param.grad is not None else torch.zeros_like(param, dtype=torch.float32)
        dist.all_reduce(grad, op=dist.ReduceOp.AVG, group=cp_group)
        if param.grad is None:
            param.grad = grad.to(param.dtype)
        else:
            param.grad.copy_(grad.to(param.grad.dtype))


def _assert_tensor_group_match(label: str, actual: torch.Tensor, ref: torch.Tensor, *, cos_min: float, norm_rtol: float):
    cos = cos_sim(actual, ref, label=label)
    ref_norm = ref.float().norm().item()
    act_norm = actual.float().norm().item()
    ratio = act_norm / max(ref_norm, 1e-12)
    assert cos >= cos_min, f"{label}: cosine {cos:.5f} < {cos_min}"
    assert abs(ratio - 1.0) <= norm_rtol, f"{label}: norm ratio {ratio:.4f} outside 1 +/- {norm_rtol}"


def _run_cp1_baseline(config: Lfm2MoeConfig, base_state: dict[str, torch.Tensor], batches: list[dict], device: torch.device):
    ref_model = _build_base_model(config, base_state, device)
    assert apply_fused_short_conv(ref_model) == 2
    opt = torch.optim.AdamW(ref_model.parameters(), lr=LR)
    losses: list[float] = []
    step0_grads: dict[str, torch.Tensor] = {}
    for step, batch in enumerate(batches):
        opt.zero_grad(set_to_none=True)
        loss = _forward_cp1(ref_model, batch)
        loss.backward()
        if step == 0:
            step0_grads = {n: p.grad.detach().float().clone() for n, p in ref_model.named_parameters() if p.grad is not None}
        losses.append(float(loss.item()))
        opt.step()
    final_weights = {n: p.detach().float().clone() for n, p in ref_model.named_parameters()}
    del ref_model, opt
    cleanup_memory()
    return losses, step0_grads, final_weights


def test_full_ft_cp2_vs_cp1(ctx, config: Lfm2MoeConfig, base_state: dict[str, torch.Tensor], batches: list[dict]) -> None:
    cp_config = ParallelismConfig(world_size=2, gpus_per_node=2, nvlink_domain_size=2, cp_size=2).cp_config()
    ref_losses, ref_grads, ref_weights = _run_cp1_baseline(config, base_state, batches, ctx.device)

    cp_model = UlyssesModel(_build_base_model(config, base_state, ctx.device), cp_config)
    opt = torch.optim.AdamW(cp_model.parameters(), lr=LR)
    cp_losses: list[float] = []
    step0_grads: dict[str, torch.Tensor] = {}
    for step, batch in enumerate(batches):
        opt.zero_grad(set_to_none=True)
        out = cp_model(
            input_ids=batch["input_ids"],
            position_ids=batch["position_ids"],
            labels=batch["labels"],
            seq_idx=batch["seq_idx"],
        )
        out.loss.backward()
        _sync_cp_grads(cp_model, cp_config.process_group)
        if step == 0:
            step0_grads = {n: p.grad.detach().float().clone() for n, p in cp_model.named_parameters() if p.grad is not None}
        mean_loss = out.loss.detach().clone()
        dist.all_reduce(mean_loss, op=dist.ReduceOp.AVG, group=cp_config.process_group)
        cp_losses.append(float(mean_loss.item()))
        opt.step()

    for step, (c_loss, r_loss) in enumerate(zip(cp_losses, ref_losses, strict=True)):
        assert abs(c_loss - r_loss) <= 2e-2, f"full_ft step {step}: cp2={c_loss:.5f} vs cp1={r_loss:.5f}"

    assert step0_grads.keys() == ref_grads.keys()
    for tag, pred in (
        ("conv", lambda n: ".conv." in n),
        ("attn", lambda n: ".self_attn." in n),
        ("moe", lambda n: ".feed_forward." in n),
    ):
        names = sorted(n for n in ref_grads if pred(n))
        assert names
        g_act = torch.cat([step0_grads[n].reshape(-1) for n in names])
        g_ref = torch.cat([ref_grads[n].reshape(-1) for n in names])
        _assert_tensor_group_match(f"full_ft step0 {tag} grad", g_act, g_ref, cos_min=0.985, norm_rtol=0.10)

    final_cp = {n: p.detach().float().clone() for n, p in cp_model.named_parameters()}
    max_w_diff = max((final_cp[n] - ref_weights[n]).abs().max().item() for n in ref_weights)
    assert max_w_diff <= 2e-2, f"full_ft max weight diff {max_w_diff:.4e}"
    log(f"  full_ft CP=2 vs CP=1: losses={[round(x, 4) for x in cp_losses]}, max_w_diff={max_w_diff:.3e}")
    del cp_model, opt
    cleanup_memory()
    ctx.barrier()


def test_cp2_ep2_vs_cp1(ctx, config: Lfm2MoeConfig, base_state: dict[str, torch.Tensor], batches: list[dict]) -> None:
    """Compare ``CP=2 + EP=2`` against ``CP=1 + EP=2`` across every conv, attention, router, and local EP expert weight."""
    pc_ref = ParallelismConfig(
        world_size=2, gpus_per_node=2, nvlink_domain_size=2, ep_size=2, cp_size=1, ep_fp32_router=True
    )
    pc_cp = ParallelismConfig(
        world_size=2, gpus_per_node=2, nvlink_domain_size=2, ep_size=2, cp_size=2, ep_fp32_router=True
    )

    ref_model = apply_ep_layers(_build_base_model(config, base_state, ctx.device), pc_ref.ep_config())
    assert apply_fused_short_conv(ref_model) == 2
    ref_ep_layers = [m for m in ref_model.modules() if isinstance(m, EPMoELayerBase)]
    opt_ref = torch.optim.AdamW(ref_model.parameters(), lr=LR)

    ref_losses: list[float] = []
    ref_grads: dict[str, torch.Tensor] = {}
    try:
        for step, batch in enumerate(batches):
            opt_ref.zero_grad(set_to_none=True)
            loss = _forward_cp1(ref_model, batch)
            loss.backward()
            _sync_ep_cp_grads(ref_model, ref_ep_layers, dist.group.WORLD)
            if step == 0:
                ref_grads = {n: p.grad.detach().float().clone() for n, p in ref_model.named_parameters() if p.grad is not None}
            ref_losses.append(float(loss.item()))
            opt_ref.step()
        ref_weights = {n: p.detach().float().clone() for n, p in ref_model.named_parameters()}
    finally:
        dist.barrier()
        for layer in ref_ep_layers:
            layer.dispatcher.destroy()
        dist.barrier()
        del ref_model, opt_ref
        cleanup_memory()

    model = apply_ep_layers(_build_base_model(config, base_state, ctx.device), pc_cp.ep_config())
    ep_layers = [m for m in model.modules() if isinstance(m, EPMoELayerBase)]
    cp_config = pc_cp.cp_config()
    cp_ep_model = UlyssesModel(model, cp_config)
    opt = torch.optim.AdamW(cp_ep_model.parameters(), lr=LR)

    try:
        ep_losses: list[float] = []
        step0_grads: dict[str, torch.Tensor] = {}
        for step, batch in enumerate(batches):
            opt.zero_grad(set_to_none=True)
            out = cp_ep_model(
                input_ids=batch["input_ids"],
                position_ids=batch["position_ids"],
                labels=batch["labels"],
                seq_idx=batch["seq_idx"],
            )
            out.loss.backward()
            _sync_ep_cp_grads(cp_ep_model, ep_layers, cp_config.process_group)
            if step == 0:
                step0_grads = {
                    strip_cp_attention_level(n): p.grad.detach().float().clone()
                    for n, p in cp_ep_model.named_parameters()
                    if p.grad is not None
                }
            mean_loss = out.loss.detach().clone()
            dist.all_reduce(mean_loss, op=dist.ReduceOp.AVG, group=cp_config.process_group)
            ep_losses.append(float(mean_loss.item()))
            opt.step()

        for step, (c_loss, r_loss) in enumerate(zip(ep_losses, ref_losses, strict=True)):
            assert abs(c_loss - r_loss) <= 2e-2, f"cp+ep step {step}: cp2_ep2={c_loss:.5f} vs cp1_ep2={r_loss:.5f}"

        assert step0_grads.keys() == ref_grads.keys()
        for tag, pred in (
            ("conv", lambda n: ".conv." in n),
            ("attn", lambda n: ".self_attn." in n),
            ("ep_experts", lambda n: ".feed_forward." in n and ".gate." not in n),
            ("router", lambda n: ".feed_forward.gate." in n),
        ):
            names = sorted(n for n in ref_grads if pred(n))
            assert names, f"missing parameter group {tag}"
            g_act = torch.cat([step0_grads[n].reshape(-1) for n in names])
            g_ref = torch.cat([ref_grads[n].reshape(-1) for n in names])
            _assert_tensor_group_match(f"cp+ep step0 {tag} grad", g_act, g_ref, cos_min=0.985, norm_rtol=0.10)

        final_cp_ep = {strip_cp_attention_level(n): p.detach().float() for n, p in cp_ep_model.named_parameters()}
        max_w_diff = max((final_cp_ep[n] - ref_weights[n]).abs().max().item() for n in ref_weights)
        assert max_w_diff <= 2e-2, f"cp+ep max weight diff {max_w_diff:.4e}"
        log(f"  CP=2+EP=2 vs CP=1+EP=2: losses={[round(x, 4) for x in ep_losses]}, max_w_diff={max_w_diff:.3e}")
    finally:
        dist.barrier()
        for layer in ep_layers:
            layer.dispatcher.destroy()
        dist.barrier()
        del cp_ep_model, opt
        cleanup_memory()


def test_lora_cp2_vs_cp1(ctx, config: Lfm2MoeConfig, base_state: dict[str, torch.Tensor], batches: list[dict]) -> None:
    lora_cfg = LoraConfig(r=8, lora_alpha=16, target_modules=LORA_TARGETS, bias="none")
    cp_config = ParallelismConfig(world_size=2, gpus_per_node=2, nvlink_domain_size=2, cp_size=2).cp_config()

    torch.manual_seed(SEED + 7)
    ref_base = _build_base_model(config, base_state, ctx.device)
    assert apply_fused_short_conv(ref_base) == 2
    peft_ref = get_peft_model(ref_base, lora_cfg).train()
    ref_lora_init = {
        plain_adapter_key(n): p.detach().clone() for n, p in peft_ref.named_parameters() if "lora_" in n
    }

    peft_cp = get_peft_model(UlyssesModel(_build_base_model(config, base_state, ctx.device), cp_config), lora_cfg).train()
    apply_cp_adapter_trainability(peft_cp)
    verify_adapters_trainable(peft_cp)
    with torch.no_grad():
        for name, param in peft_cp.named_parameters():
            if "lora_" in name:
                param.copy_(ref_lora_init[plain_adapter_key(name)].to(param.device, param.dtype))

    opt_ref = torch.optim.AdamW([p for p in peft_ref.parameters() if p.requires_grad], lr=LR)
    opt_cp = torch.optim.AdamW([p for p in peft_cp.parameters() if p.requires_grad], lr=LR)

    ref_losses, cp_losses = [], []
    ref_step0, cp_step0 = {}, {}
    for step, batch in enumerate(batches):
        opt_ref.zero_grad(set_to_none=True)
        loss_r = _forward_cp1(peft_ref, batch)
        loss_r.backward()
        if step == 0:
            ref_step0 = {
                plain_adapter_key(n): p.grad.detach().float().clone()
                for n, p in peft_ref.named_parameters()
                if p.requires_grad and p.grad is not None
            }
        ref_losses.append(float(loss_r.item()))
        opt_ref.step()

        opt_cp.zero_grad(set_to_none=True)
        out_c = peft_cp(
            input_ids=batch["input_ids"],
            position_ids=batch["position_ids"],
            labels=batch["labels"],
            seq_idx=batch["seq_idx"],
        )
        out_c.loss.backward()
        _sync_cp_grads(peft_cp, cp_config.process_group)
        if step == 0:
            cp_step0 = {
                plain_adapter_key(n): p.grad.detach().float().clone()
                for n, p in peft_cp.named_parameters()
                if p.requires_grad and p.grad is not None
            }
        mean_c = out_c.loss.detach().clone()
        dist.all_reduce(mean_c, op=dist.ReduceOp.AVG, group=cp_config.process_group)
        cp_losses.append(float(mean_c.item()))
        opt_cp.step()

    assert cp_step0.keys() == ref_step0.keys()
    assert any(".conv.out_proj." in n and cp_step0[n].abs().sum().item() > 0 for n in cp_step0)
    assert any(".self_attn.out_proj." in n and cp_step0[n].abs().sum().item() > 0 for n in cp_step0)

    for step, (c_loss, r_loss) in enumerate(zip(cp_losses, ref_losses, strict=True)):
        assert abs(c_loss - r_loss) <= 1e-2, f"lora step {step}: cp2={c_loss:.5f} vs cp1={r_loss:.5f}"

    g_act = torch.cat([cp_step0[n].reshape(-1) for n in sorted(ref_step0)])
    g_ref = torch.cat([ref_step0[n].reshape(-1) for n in sorted(ref_step0)])
    _assert_tensor_group_match("lora step0 grad", g_act, g_ref, cos_min=0.985, norm_rtol=0.10)

    final_ref = {plain_adapter_key(n): p.detach().float().clone() for n, p in peft_ref.named_parameters() if "lora_" in n}
    final_cp = {plain_adapter_key(n): p.detach().float().clone() for n, p in peft_cp.named_parameters() if "lora_" in n}
    max_w_diff = max((final_cp[n] - final_ref[n]).abs().max().item() for n in final_ref)
    assert max_w_diff <= 2e-2, f"lora max weight diff {max_w_diff:.4e}"
    log(f"  LoRA CP=2 vs CP=1: losses={[round(x, 4) for x in cp_losses]}, max_w_diff={max_w_diff:.3e}")
    del peft_ref, peft_cp, opt_ref, opt_cp
    cleanup_memory()
    ctx.barrier()


def test_cp2_peak_activation_vram_reduction(ctx) -> None:
    cfg = _tiny_lfm2_moe_config(hidden_size=512, num_heads=8, num_kv_heads=4, num_experts=4)
    torch.manual_seed(SEED)
    base_state = {k: v.detach().to(ctx.device).clone() for k, v in Lfm2MoeForCausalLM(cfg).state_dict().items()}
    for tensor in base_state.values():
        dist.broadcast(tensor, src=0)

    B, T = 2, 2048
    ids = torch.randint(2, cfg.vocab_size, (B, T), device=ctx.device, dtype=torch.long)
    pos = torch.arange(T, device=ctx.device, dtype=torch.long).unsqueeze(0).expand(B, -1)
    seq_idx = torch.zeros((B, T), device=ctx.device, dtype=torch.int32)
    dist.broadcast(ids, src=0)
    labels = ids.clone()
    labels[:, 0] = LABEL_IGNORE_INDEX

    peak_cp1_t = torch.zeros(1, device=ctx.device, dtype=torch.int64)
    if ctx.rank == 0:
        ref = _build_base_model(cfg, base_state, ctx.device)
        apply_fused_short_conv(ref)
        torch.cuda.synchronize()
        base_mem = torch.cuda.memory_allocated(ctx.device)
        torch.cuda.reset_peak_memory_stats(ctx.device)
        loss = ref(input_ids=ids, position_ids=pos, labels=labels, seq_idx=seq_idx, use_cache=False).loss
        loss.backward()
        torch.cuda.synchronize()
        peak_cp1_t[0] = torch.cuda.max_memory_allocated(ctx.device) - base_mem
        del ref, loss
        cleanup_memory()
    dist.broadcast(peak_cp1_t, src=0)
    ctx.barrier()

    cp_config = ParallelismConfig(world_size=2, gpus_per_node=2, nvlink_domain_size=2, cp_size=2).cp_config()
    cp_model = UlyssesModel(_build_base_model(cfg, base_state, ctx.device), cp_config)
    torch.cuda.synchronize()
    base_mem_cp2 = torch.cuda.memory_allocated(ctx.device)
    torch.cuda.reset_peak_memory_stats(ctx.device)
    out = cp_model(input_ids=ids, position_ids=pos, labels=labels, seq_idx=seq_idx)
    out.loss.backward()
    torch.cuda.synchronize()
    peak_cp2 = torch.cuda.max_memory_allocated(ctx.device) - base_mem_cp2
    peak_cp1 = int(peak_cp1_t.item())
    log(
        f"  [Rank {ctx.rank}] peak activation VRAM (B={B}, T={T}, bf16): "
        f"CP=1={peak_cp1 / (1024**2):.1f} MiB, CP=2={peak_cp2 / (1024**2):.1f} MiB "
        f"({100.0 * peak_cp2 / peak_cp1:.1f}%)"
    )
    assert peak_cp2 < peak_cp1 * 0.75, f"expected >=25% activation VRAM drop, got CP=2={peak_cp2} vs CP=1={peak_cp1}"
    del cp_model, out
    cleanup_memory()
    ctx.barrier()


@gpu_test_main(exact_world_size=2, prefix="cp_lfm2_sft", partial_state=False)
def run(ctx) -> dict:
    assert os.environ.get("CAUSAL_CONV1D_DETERMINISTIC") == "1"
    enable_full_determinism(SEED)
    config = _tiny_lfm2_moe_config()
    torch.manual_seed(SEED)
    raw = Lfm2MoeForCausalLM(config).to(ctx.device)
    base_state = {k: v.detach().clone() for k, v in raw.state_dict().items()}
    for tensor in base_state.values():
        dist.broadcast(tensor, src=0)
    del raw
    cleanup_memory()

    batches = _packed_batches(config.vocab_size, ctx.device)
    for b in batches:
        dist.broadcast(b["input_ids"], src=0)
        dist.broadcast(b["labels"], src=0)

    checks: dict[str, bool] = {}
    record_check(checks, "full_ft_cp2_vs_cp1", lambda: test_full_ft_cp2_vs_cp1(ctx, config, base_state, batches))
    record_check(checks, "cp2_ep2_vs_cp1", lambda: test_cp2_ep2_vs_cp1(ctx, config, base_state, batches))
    record_check(checks, "lora_cp2_vs_cp1", lambda: test_lora_cp2_vs_cp1(ctx, config, base_state, batches))
    record_check(checks, "peak_activation_vram_reduction", lambda: test_cp2_peak_activation_vram_reduction(ctx))
    return {"checks": checks}


if __name__ == "__main__":
    run()
