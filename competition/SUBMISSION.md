# Submission

## Track

- Track: opt-hf
- Model: LiquidAI/LFM2.5-24B-A2B
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): none
- Best-use tracks: none
- Team lead: @shReYas0363
- Branch of the public fork that holds the final code: work
- Writeup: https://huggingface.co/spaces/shReYas0363/halo-lfm25-optimization
- X post: https://x.com/Shrey3007/status/2132382618218115126

## What changed and why

Speed up supervised fine-tuning and unlock 128k long-context training for `LiquidAI/LFM2.5-24B-A2B` in Halo for the Hugging Face optimization track (`opt-hf`). We combine two optimizations into a single drop-in + long-context upgrade for LiquidAI LFM2 / LFM2.5 (`Lfm2MoeForCausalLM` and `Lfm2ForCausalLM`, 30 ShortConv + 10 GQA layers on `LFM2.5-24B-A2B`):
1. **Default-on Fused Token-Major Triton ShortConv (`halo/kernels/short_conv.py`, `halo/models/families/lfm2.py`):** Replaces the unfused `[B, T, 3D] -> [B, 3D, T]` transpose + `Bx` materialization + `causal_conv1d_fn` + `C * out` + reverse transpose with single-pass token-major Triton kernels in registers, saving only `(bcx, weight, seq_idx)` and recomputing intermediates in backward while leaving `in_proj`/`out_proj` untouched for PEFT/LoRA.
2. **2-Token Halo-Exchange Context Parallelism (`halo/distributed/context_parallel/short_conv.py`, `families.py`, `ulysses_model.py`, `model_rules.py`):** Extends those Triton kernels with non-blocking 2-token P2P boundary halos (`dist.batch_isend_irecv`) and seam-aware `seq_idx` isolation, registers `Lfm2UlyssesAttention` for the 10 GQA layers, and unblocks `EP+CP` (`examples/sft/lfm2/lfm2.5-24b-a2b-ep4-cp4.yaml`) up to full 128k context.

## Result

Headline (`4x NVIDIA H200 139.8 GiB`, `LiquidAI/LFM2.5-24B-A2B`, BF16, `EP=4`, FineWeb-Edu `sample-10BT`, `seed=42`, `repeats=3`, `CAUSAL_CONV1D_DETERMINISTIC=1`):
- `EP=4, GC=True` at `32k, B=1`: **15,194.7 -> 15,667.5 tok/s/GPU** (`2156.54 -> 2091.46 ms`, `+3.02%`), with faster step time across every point `1k..32k` (`B=1` and `max_batch`, `+1.52%` to `+3.69%`, zero slowdowns).
- `EP=4, GC=False` peak VRAM saved (`B=1`): `-488.7 MiB` at `2k`, `-962.0 MiB` at `4k`, **-1,944.4 MiB (1.90 GiB)** at `8k` (`88.46 -> 86.56 GiB`, `16,843.6 -> 17,346.1 tok/s/GPU`).
- End-to-end 8-step `sft.py` UltraChat check (`16k, B=2`, `EP=4`): `train_runtime` **37.44s -> 18.23s** (`13,850 -> 16,090` avg tok/s/GPU).
- Long-context `EP4+CP4` unlock (`packing=False`): base refuses `CP=4` (`CPConfigError`) and OOMs at `64k, B=1` under `EP4+CP1`; `work` runs `32k B=1` at **47.72 GiB** (`11,979.3 tok/s/GPU`, `-55.1%` peak VRAM vs base `106.19 GiB`), `64k B=1` at **56.50 GiB** (`11,343.0 tok/s/GPU`), `64k B=2` at **76.22 GiB** (`11,513.8 tok/s/GPU`), `64k B=1 EP4+CP2` at **76.31 GiB** (`11,540.1 tok/s/GPU`), `128k B=1` at **76.22 GiB** (`9,080.0 tok/s/GPU`), and `128k max_batch=2` at **115.69 GiB** (`9,160.9 tok/s/GPU`).

## How to reproduce

Base-compatible SFT benchmark (runs identically on `base_commit` and submission on 4x H200, ~3 min):

```bash
torchrun --nproc_per_node=4 scripts/training/sft.py examples/sft/lfm2/lfm2.5-8b-a1b-ultrachat-ep2.yaml --model_name_or_path=LiquidAI/LFM2.5-24B-A2B --expert_parallel_size=4 --max_length=16384 --per_device_train_batch_size=2 --gradient_accumulation_steps=1 --gradient_checkpointing=true --max_steps=8 --warmup_steps=0 --eval_strategy=no --save_strategy=no --report_to=none --enable_efficiency_metrics=true --output_dir=/tmp/halo_repro_sft
```

Long-context `EP4+CP4` post-training (submission branch, 4x H200):

```bash
torchrun --nproc_per_node=4 scripts/training/sft.py examples/sft/lfm2/lfm2.5-24b-a2b-ep4-cp4.yaml --max_steps=4 --eval_strategy=no --save_strategy=no --report_to=none --output_dir=/tmp/halo_repro_cp4
```

## What it builds on

- `Dao-AILab/causal-conv1d` (unfused fallback path and reference behavior)
- FlashAttention, DeepEP, and HuggingFace Transformers `Lfm2MoeForCausalLM` / `Lfm2ForCausalLM`

## Limits

- Fused ShortConv targets `conv_L_cache == 3`, `conv_bias is None`, and `attention_mask is None` (or `seq_idx` packed rows), falling back to transformers `forward` on unsupported `CP=1` inputs.
- Context Parallelism requires text `lfm2`/`lfm2_moe` with `packing=false`, local chunk length >= 2, and `cp_size` dividing `num_key_value_heads`. At `64k` `EP4+CP4`, single-step `B=4` (`93.20 GiB`) and `B=5` (`112.92 GiB`) probes succeeded while `B=5` multi-step timed repeats hit reserved fragmentation OOM; `128k` true 3-repeat max batch is `2`.

## Acknowledgment

- Rules read and accepted by: @shReYas0363, 2026-12-13
