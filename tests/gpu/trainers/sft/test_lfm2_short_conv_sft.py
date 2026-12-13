#!/usr/bin/env python
"""End-to-end GPU SFT integration test for fused LFM2 ShortConv: fixed-seed packed SFT parity (full fine-tune and
LoRA) and peak activation VRAM reduction."""

import copy
import os
from unittest import mock

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers.models.lfm2_moe import Lfm2MoeConfig, Lfm2MoeForCausalLM
from trl import SFTConfig

from halo.data.collators.factory import select_data_collator
from halo.distributed.parallelism_config import ParallelismConfig
from halo.entrypoints.data_setup import disable_trl_dataset_prep
from halo.models.families import lfm2 as lfm2_family
from halo.models.families.lfm2 import apply_fused_short_conv
from halo.trainers.sft import DistributedSFTTrainer
from tests.common.harness import gpu_test_main, record_check
from tests.common.memory import cleanup_memory
from tests.common.models import TINY_LFM2_MOE_CONFIG
from tests.common.rank_log import log
from tests.common.tiny_models import word_level_tokenizer
from tests.common.training_checks import step_losses

SEED = 42
STEPS = 4
SEQ_LEN = 256
# Boundaries at 63, 128, 192 cross the kernel's 64-token tile edges.
DOC_LENGTHS = [63, 65, 64, 64]
LORA_TARGETS = ["in_proj", "out_proj", "q_proj", "v_proj"]


def _packed_dataset(vocab_size: int, num_rows: int = 16) -> Dataset:
    gen = torch.Generator().manual_seed(SEED)
    rows = []
    for _ in range(num_rows):
        ids = torch.randint(2, vocab_size, (SEQ_LEN,), generator=gen).tolist()
        rows.append({"input_ids": ids, "seq_lengths": list(DOC_LENGTHS)})
    return Dataset.from_list(rows)


def _tiny_config() -> Lfm2MoeConfig:
    cfg = Lfm2MoeConfig(**TINY_LFM2_MOE_CONFIG)
    cfg._attn_implementation = "flash_attention_2"
    return cfg


def _run_packed_sft(
    base_state_dict: dict[str, torch.Tensor],
    config: Lfm2MoeConfig,
    tokenizer,
    dataset: Dataset,
    output_dir: str,
    *,
    use_fused: bool,
    use_lora: bool,
) -> tuple[list[float], int, dict[str, float]]:
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    model = Lfm2MoeForCausalLM(config)
    model.load_state_dict({k: v.clone() for k, v in base_state_dict.items()})
    model.to(device="cuda", dtype=torch.bfloat16)

    if use_fused:
        assert apply_fused_short_conv(model) == 3

    if use_lora:
        torch.manual_seed(SEED)
        model = get_peft_model(model, LoraConfig(r=8, lora_alpha=16, target_modules=LORA_TARGETS))

    before_params = {
        name: p.detach().float().clone()
        for name, p in model.named_parameters()
        if ("lora_" in name and p.requires_grad) or ".conv.conv." in name
    }

    collator = select_data_collator(
        tokenizer=tokenizer,
        packing=True,
        train_on_completions_only=False,
        model_config=model.config,
    )
    sample = collator([dataset[0]])
    assert "seq_idx" in sample and "attention_mask" not in sample

    sft_config = SFTConfig(
        output_dir=output_dir,
        max_steps=STEPS,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=1,
        learning_rate=5e-4,
        lr_scheduler_type="constant",
        bf16=True,
        gradient_checkpointing=False,
        use_liger_kernel=False,
        packing=True,
        max_length=SEQ_LEN,
        logging_steps=1,
        save_strategy="no",
        report_to="none",
        logging_nan_inf_filter=False,
        dataloader_num_workers=0,
        seed=SEED,
        data_seed=SEED,
        remove_unused_columns=False,
    )
    disable_trl_dataset_prep(sft_config)

    call_count = 0
    real_fused = lfm2_family.fused_short_conv

    def _counting_fused(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        return real_fused(*args, **kwargs)

    patch_ctx = (
        mock.patch.object(lfm2_family, "fused_short_conv", side_effect=_counting_fused)
        if use_fused
        else mock.patch.object(
            lfm2_family, "fused_short_conv", side_effect=AssertionError("fused_short_conv ran when off")
        )
    )

    trainer = DistributedSFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=dataset,
        processing_class=tokenizer,
        data_collator=collator,
        parallelism_config=ParallelismConfig(),
    )
    with patch_ctx:
        trainer.train()

    losses = step_losses(trainer)
    deltas = {
        name: (p.detach().float() - before_params[name]).norm().item()
        for name, p in model.named_parameters()
        if name in before_params
    }
    trainer.cleanup_ep()
    del trainer, model
    cleanup_memory()
    return losses, call_count, deltas


def test_full_ft_packed_sft_parity(ctx, base_state, config, tokenizer, dataset) -> None:
    unfused_losses, u_calls, _ = _run_packed_sft(
        base_state, config, tokenizer, dataset, os.path.join(ctx.output_dir, "full_unfused"),
        use_fused=False, use_lora=False,
    )  # fmt: skip
    fused_losses, f_calls, _ = _run_packed_sft(
        base_state, config, tokenizer, dataset, os.path.join(ctx.output_dir, "full_fused"),
        use_fused=True, use_lora=False,
    )  # fmt: skip
    log(f"  full_ft unfused={unfused_losses}, fused={fused_losses}, calls={f_calls}")
    assert u_calls == 0 and f_calls >= STEPS * 3
    assert len(unfused_losses) == STEPS and len(fused_losses) == STEPS
    assert abs(fused_losses[0] - unfused_losses[0]) < 5e-3
    for step, (f_loss, u_loss) in enumerate(zip(fused_losses, unfused_losses, strict=True), start=1):
        assert abs(f_loss - u_loss) < 2e-2, f"step {step}: fused={f_loss:.5f} vs unfused={u_loss:.5f}"


def test_lora_packed_sft_parity(ctx, base_state, config, tokenizer, dataset) -> None:
    unfused_losses, u_calls, _ = _run_packed_sft(
        base_state, config, tokenizer, dataset, os.path.join(ctx.output_dir, "lora_unfused"),
        use_fused=False, use_lora=True,
    )  # fmt: skip
    fused_losses, f_calls, deltas = _run_packed_sft(
        base_state, config, tokenizer, dataset, os.path.join(ctx.output_dir, "lora_fused"),
        use_fused=True, use_lora=True,
    )  # fmt: skip
    log(f"  lora unfused={unfused_losses}, fused={fused_losses}, calls={f_calls}")
    assert u_calls == 0 and f_calls >= STEPS * 3
    assert len(unfused_losses) == STEPS and len(fused_losses) == STEPS
    for step, (f_loss, u_loss) in enumerate(zip(fused_losses, unfused_losses, strict=True), start=1):
        assert abs(f_loss - u_loss) < 2e-2, f"step {step}: fused={f_loss:.5f} vs unfused={u_loss:.5f}"
    assert any("in_proj" in name and delta > 0 for name, delta in deltas.items())
    assert any("out_proj" in name and delta > 0 for name, delta in deltas.items())
    for name, delta in deltas.items():
        if ".conv.conv." in name:
            assert delta == 0.0, f"frozen conv parameter {name} changed by {delta}"


def test_peak_activation_vram_reduction() -> None:
    cfg = Lfm2MoeConfig(
        vocab_size=1024,
        hidden_size=2048,
        intermediate_size=2048,
        num_hidden_layers=6,
        num_dense_layers=6,
        layer_types=["conv", "conv", "conv", "full_attention", "conv", "conv"],
        num_attention_heads=16,
        num_key_value_heads=4,
        conv_L_cache=3,
        conv_bias=False,
        max_position_embeddings=8192,
        tie_word_embeddings=True,
    )
    cfg._attn_implementation = "flash_attention_2"

    torch.manual_seed(SEED)
    unfused_model = Lfm2MoeForCausalLM(cfg).to(device="cuda", dtype=torch.bfloat16)
    fused_model = copy.deepcopy(unfused_model)
    assert apply_fused_short_conv(fused_model) == 5

    T = 4096
    input_ids = torch.randint(0, 1024, (1, T), device="cuda")
    position_ids = torch.cat([torch.arange(1024), torch.arange(1024), torch.arange(2048)]).unsqueeze(0).cuda()
    seq_idx = ((position_ids == 0).cumsum(dim=1) - 1).to(torch.int32)
    labels = input_ids.clone()

    def _measure_step(model):
        model.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        out = model(input_ids=input_ids, position_ids=position_ids, seq_idx=seq_idx, labels=labels, use_cache=False)
        torch.cuda.synchronize()
        post_fwd = torch.cuda.memory_allocated() - base
        out.loss.backward()
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() - base
        del out
        model.zero_grad(set_to_none=True)
        cleanup_memory()
        return post_fwd, peak

    # Warm up both models so Triton and cuBLAS/FA2 allocations settle before measuring.
    _measure_step(unfused_model)
    _measure_step(fused_model)
    unfused_fwd, unfused_peak = _measure_step(unfused_model)
    fused_fwd, fused_peak = _measure_step(fused_model)

    mib = 1024**2
    log(
        f"  6-layer packed T={T} bf16: "
        f"post_fwd unfused={unfused_fwd / mib:.1f} MiB vs fused={fused_fwd / mib:.1f} MiB; "
        f"peak unfused={unfused_peak / mib:.1f} MiB vs fused={fused_peak / mib:.1f} MiB "
        f"(saved={(unfused_peak - fused_peak) / mib:.1f} MiB)"
    )
    assert fused_fwd < unfused_fwd - 50 * mib
    assert fused_peak < unfused_peak - 50 * mib


@gpu_test_main(exact_world_size=1, prefix="lfm2_short_conv_sft")
def run(ctx) -> dict:
    config = _tiny_config()
    words = [f"w{i}" for i in range(config.vocab_size - 2)]
    tokenizer = word_level_tokenizer(words)
    tokenizer.padding_side = "right"
    dataset = _packed_dataset(config.vocab_size)

    torch.manual_seed(SEED)
    base_state = {k: v.detach().clone() for k, v in Lfm2MoeForCausalLM(config).state_dict().items()}

    checks: dict[str, bool] = {}
    record_check(
        checks,
        "full_ft_packed_sft_parity",
        lambda: test_full_ft_packed_sft_parity(ctx, base_state, config, tokenizer, dataset),
    )
    record_check(
        checks,
        "lora_packed_sft_parity",
        lambda: test_lora_packed_sft_parity(ctx, base_state, config, tokenizer, dataset),
    )
    record_check(checks, "peak_activation_vram_reduction", test_peak_activation_vram_reduction)
    return {"checks": checks}


if __name__ == "__main__":
    run()
