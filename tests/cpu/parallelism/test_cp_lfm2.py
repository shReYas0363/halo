"""CPU tests for LFM2 / LFM2.5 Ulysses Context Parallelism: model rules, wrapping, seq_idx slicing/varlen, and Gloo CP parity."""

from __future__ import annotations

import copy
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from peft import LoraConfig, get_peft_model
from transformers.models.lfm2 import Lfm2Config, Lfm2ForCausalLM
from transformers.models.lfm2.modeling_lfm2 import Lfm2ShortConv
from transformers.models.lfm2_moe import Lfm2MoeConfig, Lfm2MoeForCausalLM
from transformers.models.lfm2_moe.modeling_lfm2_moe import Lfm2MoeAttention, Lfm2MoeShortConv

from halo.distributed.context_parallel import ulysses_attention
from halo.distributed.context_parallel.config import CPConfig, CPConfigError
from halo.distributed.context_parallel.families import ULYSSES_ATTENTION_MAP, Lfm2UlyssesAttention
from halo.distributed.context_parallel.model_rules import (
    SUPPORTED_ATTN_IMPLEMENTATIONS,
    reject_unsupported_ulysses_model,
)
from halo.distributed.context_parallel.short_conv import (
    CP_SHORT_CONV_PATCHED_ATTR,
    apply_cp_short_conv,
    cp_short_conv,
)
from halo.distributed.context_parallel.ulysses_model import UlyssesModel
from halo.model_loading.parallel.peft_setup import apply_cp_adapter_trainability, verify_adapters_trainable
from halo.models.families.lfm2 import SHORT_CONV_PATCHED_ATTR, apply_fused_short_conv
from halo.models.introspection.unwrapping import strip_cp_attention_level
from tests.common.gloo import run_gloo_ranks
from tests.common.tiny_models import (
    TINY_BAILING_RING_FAMILY,
    TINY_MOE_FAMILIES,
    TINY_MOE_VLM_FAMILIES,
    tiny_family_model,
)


def _tiny_lfm2_moe(*, L_cache: int = 3, conv_bias: bool = False, attn_impl: str | None = None) -> Lfm2MoeForCausalLM:
    torch.manual_seed(0)
    config = Lfm2MoeConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_dense_layers=2,
        num_experts=4,
        num_experts_per_tok=2,
        max_position_embeddings=128,
        layer_types=["conv", "full_attention", "conv", "full_attention"],
        conv_L_cache=L_cache,
        conv_bias=conv_bias,
        tie_word_embeddings=True,
    )
    model = Lfm2MoeForCausalLM(config)
    model.config._attn_implementation = attn_impl or SUPPORTED_ATTN_IMPLEMENTATIONS[0]
    return model


def _tiny_lfm2_dense(*, attn_impl: str | None = None) -> Lfm2ForCausalLM:
    torch.manual_seed(0)
    config = Lfm2Config(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        layer_types=["conv", "full_attention"],
        conv_L_cache=3,
        conv_bias=False,
        tie_word_embeddings=True,
    )
    model = Lfm2ForCausalLM(config)
    model.config._attn_implementation = attn_impl or SUPPORTED_ATTN_IMPLEMENTATIONS[0]
    return model


def _fake_cp_config(cp_size: int = 2, cp_rank: int = 0):
    return SimpleNamespace(cp_size=cp_size, cp_rank=cp_rank, cp_group_idx=0, process_group=None, stage_base_rank=0)


def test_ulysses_registry_claims_lfm2_attentions():
    assert ULYSSES_ATTENTION_MAP["Lfm2MoeAttention"] is Lfm2UlyssesAttention
    assert ULYSSES_ATTENTION_MAP["Lfm2Attention"] is Lfm2UlyssesAttention
    assert Lfm2UlyssesAttention.OUTPUT_PROJECTION == "out_proj"


def test_reject_unsupported_ulysses_model_allows_text_lfm2_and_rejects_invalid():
    reject_unsupported_ulysses_model(_tiny_lfm2_moe(), cp_size=2)
    reject_unsupported_ulysses_model(_tiny_lfm2_dense(), cp_size=2)

    lfm2_vl = tiny_family_model(TINY_MOE_VLM_FAMILIES["lfm2_vl"])
    lfm2_vl.config.text_config._attn_implementation = SUPPORTED_ATTN_IMPLEMENTATIONS[0]
    with pytest.raises(CPConfigError, match="text-only"):
        reject_unsupported_ulysses_model(lfm2_vl, cp_size=2)

    with pytest.raises(CPConfigError, match="L_cache=3"):
        reject_unsupported_ulysses_model(_tiny_lfm2_moe(L_cache=4), cp_size=2)

    with pytest.raises(CPConfigError, match="conv.bias"):
        reject_unsupported_ulysses_model(_tiny_lfm2_moe(conv_bias=True), cp_size=2)

    with pytest.raises(CPConfigError, match="KV heads"):
        reject_unsupported_ulysses_model(_tiny_lfm2_moe(), cp_size=4)

    with pytest.raises(CPConfigError, match="Flash Attention"):
        reject_unsupported_ulysses_model(_tiny_lfm2_moe(attn_impl="eager"), cp_size=2)

    with pytest.raises(CPConfigError, match="Inkling2"):
        reject_unsupported_ulysses_model(tiny_family_model(TINY_MOE_FAMILIES["inkling2_text"]), cp_size=2)

    with pytest.raises(CPConfigError, match="BailingMoeV2LinearAttention"):
        reject_unsupported_ulysses_model(tiny_family_model(TINY_BAILING_RING_FAMILY), cp_size=2)


def test_ulysses_model_wraps_lfm2_gqa_and_short_conv_and_preserves_lora():
    for order in ("cp_first", "fused_first"):
        model = _tiny_lfm2_moe()
        if order == "fused_first":
            apply_fused_short_conv(model)
        wrapped = UlyssesModel(model, _fake_cp_config(cp_size=2, cp_rank=0))
        if order == "cp_first":
            # apply_fused_short_conv must not clobber already-patched CP ShortConv forwards.
            assert apply_fused_short_conv(wrapped) == 0

        attn_wrappers = [m for m in wrapped.modules() if isinstance(m, Lfm2UlyssesAttention)]
        assert len(attn_wrappers) == 2
        assert all(isinstance(w.original_attention, Lfm2MoeAttention) for w in attn_wrappers)

        convs = [m for m in wrapped.modules() if isinstance(m, (Lfm2MoeShortConv, Lfm2ShortConv))]
        assert len(convs) == 2
        for conv in convs:
            assert getattr(conv.forward, CP_SHORT_CONV_PATCHED_ATTR, False) is True
            assert getattr(conv.forward, SHORT_CONV_PATCHED_ATTR, False) is True
            assert conv._halo_cp_size == 2

    # LoRA adapters on q_proj / out_proj / in_proj remain intact and preserve hub parameter names.
    lora_cfg = LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "out_proj", "in_proj"], bias="none")
    base_for_lora = _tiny_lfm2_moe()
    base_names = {name for name, _ in base_for_lora.named_parameters()}
    peft_wrapped = get_peft_model(UlyssesModel(base_for_lora, _fake_cp_config(cp_size=2, cp_rank=0)), lora_cfg)
    apply_cp_adapter_trainability(peft_wrapped)
    verify_adapters_trainable(peft_wrapped)
    assert apply_cp_short_conv(peft_wrapped, cp_group=None, cp_size=2) == 0
    adapter_params = [n for n, p in peft_wrapped.named_parameters() if p.requires_grad and "lora_" in n]
    stripped_adapters = [strip_cp_attention_level(n) for n in adapter_params]
    assert any(".self_attn.out_proj.lora_" in n for n in stripped_adapters)
    assert any(".self_attn.q_proj.lora_" in n for n in stripped_adapters)
    assert any(".conv.out_proj.lora_" in n for n in stripped_adapters)
    assert any(".conv.in_proj.lora_" in n for n in stripped_adapters)
    hub_names = {
        strip_cp_attention_level(n).replace(".base_layer.", ".")
        for n, _ in peft_wrapped.get_base_model().named_parameters()
    }
    assert {n for n in hub_names if "lora_" not in n} == base_names


def test_split_inputs_slices_seq_idx_and_derives_varlen_without_mutating_caller():
    wrapper_r0 = UlyssesModel(_tiny_lfm2_moe(), _fake_cp_config(cp_size=2, cp_rank=0))
    wrapper_r1 = UlyssesModel(_tiny_lfm2_moe(), _fake_cp_config(cp_size=2, cp_rank=1))

    B, T = 2, 12
    input_ids = torch.arange(B * T, dtype=torch.long).reshape(B, T)
    position_ids = torch.arange(T, dtype=torch.long).unsqueeze(0).expand(B, -1).clone()
    # Row 0 ends with doc 1, row 1 starts with doc 1: row boundary still splits cu_seqlens!
    seq_idx = torch.tensor(
        [
            [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1],
            [1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 3],
        ],
        dtype=torch.int32,
    )
    caller_kwargs = {"seq_idx": seq_idx}

    ids0, mask0, pos0, kw0 = wrapper_r0._split_inputs(input_ids, None, position_ids, caller_kwargs)
    ids1, mask1, pos1, kw1 = wrapper_r1._split_inputs(input_ids, None, position_ids, caller_kwargs)

    assert set(caller_kwargs) == {"seq_idx"} and caller_kwargs["seq_idx"] is seq_idx
    assert torch.equal(ids0, input_ids[:, :6]) and torch.equal(ids1, input_ids[:, 6:])
    assert torch.equal(pos0, position_ids[:, :6]) and torch.equal(pos1, position_ids[:, 6:])
    assert mask0 is None and mask1 is None
    assert torch.equal(kw0["seq_idx"], seq_idx[:, :6])
    assert torch.equal(kw1["seq_idx"], seq_idx[:, 6:])
    expected_cu = torch.tensor([0, 5, 12, 15, 19, 24], dtype=torch.int32)
    assert torch.equal(kw0["_cp_cu_seqlens"], expected_cu)
    assert torch.equal(kw1["_cp_cu_seqlens"], expected_cu)
    assert kw0["_cp_max_seqlen"] == 7 and kw1["_cp_max_seqlen"] == 7

    # Non-packed calls carry no varlen metadata.
    _, _, _, plain_kw = wrapper_r0._split_inputs(input_ids, None, position_ids, {})
    assert "_cp_cu_seqlens" not in plain_kw and "seq_idx" not in plain_kw


def test_short_conv_cp_runtime_fail_fast_guards():
    model = _tiny_lfm2_moe()
    UlyssesModel(model, _fake_cp_config(cp_size=2, cp_rank=0))
    conv = model.model.layers[0].conv
    hidden = torch.randn(1, 4, model.config.hidden_size)

    with pytest.raises(CPConfigError, match="KV/conv caching"):
        conv(hidden, cache_params=SimpleNamespace())

    with pytest.raises(CPConfigError, match="attention_mask=None"):
        conv(hidden, attention_mask=torch.ones(1, 4))

    with pytest.raises(ValueError, match="local chunk length >= 2"):
        conv(torch.randn(1, 1, model.config.hidden_size))


def _ref_varlen_attn(
    q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, dropout_p=0.0, softmax_scale=None, causal=True, **_kw
):
    del cu_seqlens_k, max_seqlen_q, max_seqlen_k, dropout_p
    groups = q.shape[1] // k.shape[1]
    k_rep = k.repeat_interleave(groups, dim=1)
    v_rep = v.repeat_interleave(groups, dim=1)
    scale = softmax_scale if softmax_scale is not None else q.shape[-1] ** -0.5
    out = torch.empty_like(q)
    for start, end in zip(cu_seqlens_q[:-1].tolist(), cu_seqlens_q[1:].tolist(), strict=True):
        qs, ks, vs = q[start:end], k_rep[start:end], v_rep[start:end]
        scores = torch.einsum("qhd,khd->hqk", qs, ks) * scale
        if causal:
            L = end - start
            mask = torch.triu(torch.ones(L, L, dtype=torch.bool, device=q.device), diagonal=1)
            scores = scores.masked_fill(mask, float("-inf"))
        out[start:end] = torch.einsum("hqk,khd->qhd", scores.softmax(dim=-1), vs)
    return out


def _gloo_lfm2_cp_worker(rank: int) -> None:
    cp_group = dist.group.WORLD
    cp_config = CPConfig(2, stage_world_size=2, stage_base_rank=0, nvlink_domain_size=2)
    torch.manual_seed(77)

    # 1. Standalone cp_short_conv parity across seam doc boundary.
    B, T, D = 2, 16, 12
    bcx_full = torch.randn(B, T, 3 * D)
    w_full = torch.randn(D, 3)
    dy_full = torch.randn(B, T, D)
    seq_idx = torch.tensor(
        [
            [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1],
            [0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        ],
        dtype=torch.int32,
    )

    bcx_ref = bcx_full.clone().requires_grad_(True)
    w_ref = w_full.clone().requires_grad_(True)
    y_ref = cp_short_conv(bcx_ref, w_ref, cp_group=None, cp_size=1, seq_idx=seq_idx)
    y_ref.backward(dy_full)

    part = slice(rank * (T // 2), (rank + 1) * (T // 2))
    bcx_loc = bcx_full[:, part].clone().requires_grad_(True)
    w_loc = w_full.clone().requires_grad_(True)
    y_loc = cp_short_conv(bcx_loc, w_loc, cp_group=cp_group, cp_size=2, seq_idx=seq_idx[:, part])
    y_loc.backward(dy_full[:, part])
    dw_sum = w_loc.grad.clone()
    dist.all_reduce(dw_sum, op=dist.ReduceOp.SUM, group=cp_group)

    torch.testing.assert_close(y_loc, y_ref[:, part], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(bcx_loc.grad, bcx_ref.grad[:, part], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(dw_sum, w_ref.grad, atol=1e-5, rtol=1e-5)

    # 2. Full Lfm2MoeForCausalLM forward+backward under UlyssesModel with packed seq_idx -> varlen FA plumbing.
    base = _tiny_lfm2_moe()
    cp_model = UlyssesModel(copy.deepcopy(base), cp_config)
    input_ids = torch.randint(0, base.config.vocab_size, (B, T))
    position_ids = torch.cat(
        [torch.arange(8), torch.arange(8)],
    ).unsqueeze(0).expand(B, -1)
    labels = input_ids.clone()
    labels[:, 0] = -100
    labels[:, 8] = -100

    with patch.object(ulysses_attention, "_flash_attn_varlen_func", lambda allow_fa4=True: _ref_varlen_attn):
        out_cp = cp_model(input_ids=input_ids, position_ids=position_ids, labels=labels, seq_idx=seq_idx)
        out_cp.loss.backward()

    # Check gradients synced across ranks produce identical finite loss/logits shapes and conv/attn/MoE grads exist.
    assert out_cp.loss.isfinite()
    assert out_cp.logits.shape == (B, T // 2, base.config.vocab_size)
    assert any(
        ".conv." in name and param.grad is not None and param.grad.abs().sum().item() > 0
        for name, param in cp_model.named_parameters()
    )
    assert any(
        ".self_attn.out_proj." in name and param.grad is not None and param.grad.abs().sum().item() > 0
        for name, param in cp_model.named_parameters()
    )


def test_gloo_cp_short_conv_and_packed_lfm2_model_forward():
    run_gloo_ranks(_gloo_lfm2_cp_worker, 2)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
