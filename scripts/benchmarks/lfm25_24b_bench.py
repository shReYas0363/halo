import argparse
import gc
import glob
import json
import math
import os
import statistics
import time
from contextlib import nullcontext

import torch
import torch.distributed as dist
import torch.nn.functional as F
from datasets import Dataset, load_dataset
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer
from transformers.models.lfm2.modeling_lfm2 import Lfm2ShortConv
from transformers.models.lfm2_moe.modeling_lfm2_moe import Lfm2MoeShortConv
from trl import SFTConfig

import halo
from halo.data.collators.factory import select_data_collator
from halo.distributed.parallelism_config import ParallelismConfig
from halo.distributed.rank_uniform_env import agree_rank_uniform_env
from halo.entrypoints.data_setup import disable_trl_dataset_prep
from halo.model_loading.parallel.loader import load_distributed_model
from halo.trainers.sft import DistributedSFTTrainer

MODEL_ID = "LiquidAI/LFM2.5-24B-A2B"
LOCAL_MODEL_DIR = "/tmp/models/lfm25_24b"
CACHE_PATH = "/outputs/bench_cache/fineweb_edu_lfm25_24b_docs.pt"
OUT_ROOT = "/outputs/final_24b_h200x4"
RUNS_DIR = f"{OUT_ROOT}/runs"
SHAPES_PATH = f"{OUT_ROOT}/ep4_gc_shapes.json"


def log0(msg: str) -> None:
    if not dist.is_initialized() or dist.get_rank() == 0:
        print(msg, flush=True)


def assert_expected_halo_root(side: str) -> None:
    real_path = os.path.realpath(halo.__file__)
    if side == "base":
        assert real_path.startswith("/mnt/halo-base/halo/"), f"Expected base halo, got {real_path}"
    elif side == "work":
        assert real_path.startswith("/mnt/halo-work/halo/"), f"Expected work halo, got {real_path}"


def load_or_build_fineweb_cache(target_tokens: int = 3_000_000) -> tuple[torch.Tensor, torch.Tensor]:
    os.makedirs(os.path.dirname(CACHE_PATH), exist_ok=True)
    if not os.path.exists(CACHE_PATH):
        tok = AutoTokenizer.from_pretrained(LOCAL_MODEL_DIR, trust_remote_code=False)
        eos = tok.eos_token_id
        log0(f"Streaming HuggingFaceFW/fineweb-edu (sample-10BT) to build {target_tokens:,} cached tokens...")
        t0 = time.perf_counter()
        ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
        token_chunks: list[int] = []
        lengths: list[int] = []
        total = 0
        for row in ds:
            text = row.get("text", "")
            if not text:
                continue
            ids = tok.encode(text, add_special_tokens=False)
            if not ids:
                continue
            ids.append(eos)
            token_chunks.extend(ids)
            lengths.append(len(ids))
            total += len(ids)
            if total >= target_tokens:
                break
        tmp = "/tmp/fineweb_edu_lfm25_24b_docs.pt"
        torch.save(
            {
                "tokens": torch.tensor(token_chunks, dtype=torch.int32),
                "lengths": torch.tensor(lengths, dtype=torch.int32),
            },
            tmp,
        )
        os.replace(tmp, CACHE_PATH) if os.path.dirname(tmp) == os.path.dirname(CACHE_PATH) else None
        import shutil

        shutil.copy2(tmp, CACHE_PATH)
        log0(f"Cached {total:,} tokens across {len(lengths)} docs to {CACHE_PATH} in {time.perf_counter() - t0:.1f}s")
    blob = torch.load(CACHE_PATH, map_location="cpu", weights_only=True)
    return blob["tokens"], blob["lengths"]


def build_batches(
    tokens: torch.Tensor,
    lengths: torch.Tensor,
    collator,
    *,
    seq_len: int,
    batch_size: int,
    num_batches: int,
    dp_rank: int,
    dp_world_size: int,
    packed: bool,
) -> list[dict]:
    doc_starts = torch.cumsum(torch.cat([torch.zeros(1, dtype=torch.int64), lengths.to(torch.int64)]), dim=0)[:-1]
    num_docs = len(lengths)
    docs_per_rank = max(1, num_docs // max(1, dp_world_size))
    doc_idx = (dp_rank * docs_per_rank) % num_docs
    tok_in_doc = 0

    batches = []
    for _ in range(num_batches):
        rows = []
        for _ in range(batch_size):
            row_ids: list[int] = []
            row_seq_lens: list[int] = []
            needed = seq_len
            while needed > 0:
                d_len = int(lengths[doc_idx].item())
                d_start = int(doc_starts[doc_idx].item()) + tok_in_doc
                avail = d_len - tok_in_doc
                take = min(avail, needed)
                row_ids.extend(tokens[d_start : d_start + take].tolist())
                row_seq_lens.append(take)
                needed -= take
                tok_in_doc += take
                if tok_in_doc >= d_len:
                    doc_idx = (doc_idx + 1) % num_docs
                    tok_in_doc = 0
            if packed:
                rows.append({"input_ids": row_ids, "seq_lengths": row_seq_lens})
            else:
                rows.append({"input_ids": row_ids, "attention_mask": [1] * seq_len})
        batch = collator(rows)
        if packed:
            assert "seq_idx" in batch and "attention_mask" not in batch, f"Unexpected packed keys: {list(batch.keys())}"
        batches.append(batch)
    return batches


def to_device_batch(batch: dict, device: torch.device) -> dict:
    return {k: v.to(device=device, non_blocking=False) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}


def run_step(trainer, model, batch_gpu: dict, *, step_optimizer: bool, clip_norm: float = 1.0) -> tuple[float, float | None]:
    inp = {k: v for k, v in batch_gpu.items()}
    loss = trainer.training_step(model, inp)
    loss_val = float(loss.detach().float().item())
    grad_norm = None
    if step_optimizer:
        gn = trainer.accelerator.clip_grad_norm_(model.parameters(), clip_norm)
        grad_norm = float(gn.item()) if isinstance(gn, torch.Tensor) else float(gn)
        trainer.optimizer.step()
        trainer.state.global_step += 1
    trainer.optimizer.zero_grad(set_to_none=True)
    return loss_val, grad_norm


def classify_kernel(name: str) -> str:
    low = name.lower()
    if "short_conv" in low or "causal_conv1d" in low:
        return "short_conv"
    if "flash" in low or "fmha" in low:
        return "flash_attn"
    if (
        "nccl" in low
        or "deep_ep" in low
        or "dispatch" in low
        or "combine" in low
        or "all_reduce" in low
        or "all_gather" in low
        or "reduce_scatter" in low
        or "intranode" in low
        or "internode" in low
    ):
        return "deepep_nccl"
    if "gemm" in low or "cublas" in low or "cutlass" in low or "nvjet" in low or "splitk" in low:
        return "gemm_cublas"
    return "other"


def profile_step(trainer, model, batch_gpu: dict, rank: int) -> dict | None:
    inp = {k: v for k, v in batch_gpu.items()}
    cm = (
        torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA], record_shapes=False)
        if rank == 0
        else nullcontext()
    )
    torch.cuda.synchronize()
    with cm as prof:
        trainer.training_step(model, inp)
    torch.cuda.synchronize()
    trainer.optimizer.zero_grad(set_to_none=True)

    if rank != 0:
        return None

    def _dev_us(ev) -> float:
        return float(getattr(ev, "self_device_time_total", getattr(ev, "device_time_total", 0)))

    events = [ev for ev in prof.key_averages() if _dev_us(ev) > 0]
    events.sort(key=_dev_us, reverse=True)
    totals_us = {"short_conv": 0.0, "flash_attn": 0.0, "gemm_cublas": 0.0, "deepep_nccl": 0.0, "other": 0.0}
    total_us = 0.0
    for ev in events:
        us = _dev_us(ev)
        cat = classify_kernel(ev.key)
        totals_us[cat] += us
        total_us += us

    top15 = [
        {
            "kernel": ev.key,
            "category": classify_kernel(ev.key),
            "cuda_ms": _dev_us(ev) / 1000.0,
            "pct": (_dev_us(ev) / total_us * 100.0) if total_us > 0 else 0.0,
            "calls": int(ev.count),
        }
        for ev in events[:15]
    ]
    return {
        "total_cuda_ms": total_us / 1000.0,
        "categories_ms": {k: v / 1000.0 for k, v in totals_us.items()},
        "categories_pct": {k: (v / total_us * 100.0 if total_us > 0 else 0.0) for k, v in totals_us.items()},
        "top15_kernels": top15,
    }


def setup_trainer(
    *,
    ep_size: int,
    cp_size: int,
    gradient_checkpointing: bool,
    packing: bool,
    max_length: int,
    out_dir: str,
):
    pc = ParallelismConfig(ep_size=ep_size, cp_size=cp_size, ep_fp32_router=True)
    model, tokenizer = load_distributed_model(
        LOCAL_MODEL_DIR,
        parallelism_config=pc,
        dtype=torch.bfloat16,
        trust_remote_code=False,
        attn_implementation=None,
        use_liger_kernel=False,
    )
    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    collator = select_data_collator(
        tokenizer=tokenizer,
        packing=packing,
        train_on_completions_only=False,
        model_config=model.config,
        use_context_parallel=(cp_size > 1),
        pad_to_multiple_of=cp_size if cp_size > 1 else None,
        emit_varlen_one_document=packing,
    )
    if collator is None:
        from halo.data.collators.padded import DataCollatorForCausalLMWithPadding

        collator = DataCollatorForCausalLMWithPadding(tokenizer=tokenizer, mlm=False)

    sft_config = SFTConfig(
        output_dir=out_dir,
        max_steps=1,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=1,
        learning_rate=5e-6,
        lr_scheduler_type="constant",
        bf16=True,
        gradient_checkpointing=gradient_checkpointing,
        use_liger_kernel=False,
        packing=packing,
        max_length=max_length,
        report_to="none",
        logging_steps=100,
        save_strategy="no",
        seed=42,
    )
    disable_trl_dataset_prep(sft_config)

    dummy_ds = Dataset.from_list(
        [
            {"input_ids": [1, 2, 3, 4], "seq_lengths": [4], "attention_mask": [1, 1, 1, 1]},
            {"input_ids": [1, 2, 3, 4], "seq_lengths": [4], "attention_mask": [1, 1, 1, 1]},
        ]
    )
    trainer = DistributedSFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=dummy_ds,
        processing_class=tokenizer,
        data_collator=collator,
        parallelism_config=pc,
        moe_balancing="bias_update",
    )
    trainer.create_optimizer()
    trainer.model.train()
    trainer.current_gradient_accumulation_steps = 1
    trainer.accelerator.sync_gradients = True
    return trainer, model, tokenizer, collator, pc


def time_shape(
    trainer,
    gpu_batches: list[dict],
    device: torch.device,
    *,
    warmup: int,
    timed: int,
) -> dict:
    trainer.optimizer.zero_grad(set_to_none=True)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    dist.barrier()
    torch.cuda.synchronize()
    step_times_ms: list[float] = []
    oom_flag = 0
    err_msg = None
    try:
        for step_i, batch_gpu in enumerate(gpu_batches[: warmup + timed]):
            dist.barrier()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            run_step(trainer, trainer.model, batch_gpu, step_optimizer=True)
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            ms_t = torch.tensor([(t1 - t0) * 1000.0], device=device, dtype=torch.float64)
            dist.all_reduce(ms_t, op=dist.ReduceOp.MAX)
            if step_i >= warmup:
                step_times_ms.append(float(ms_t.item()))
    except torch.OutOfMemoryError as e:
        oom_flag = 1
        err_msg = str(e).splitlines()[0]
        trainer.optimizer.zero_grad(set_to_none=True)
        gc.collect()
        torch.cuda.empty_cache()

    oom_t = torch.tensor([oom_flag], device=device, dtype=torch.int32)
    dist.all_reduce(oom_t, op=dist.ReduceOp.MAX)
    if int(oom_t.item()) > 0:
        return {"status": "oom", "error": err_msg or "CUDA OOM", "median_ms": None, "peak_mib": None}

    peak_bytes = torch.tensor([float(torch.cuda.max_memory_allocated(device))], device=device, dtype=torch.float64)
    dist.all_reduce(peak_bytes, op=dist.ReduceOp.MAX)
    return {
        "status": "ok",
        "median_ms": statistics.median(step_times_ms),
        "all_ms": step_times_ms,
        "peak_mib": float(peak_bytes.item()) / (1024 * 1024),
    }


def suite_prepare() -> None:
    os.makedirs(LOCAL_MODEL_DIR, exist_ok=True)
    os.makedirs(RUNS_DIR, exist_ok=True)
    t0 = time.perf_counter()
    log0(f"Downloading {MODEL_ID} to {LOCAL_MODEL_DIR}...")
    snapshot_download(MODEL_ID, local_dir=LOCAL_MODEL_DIR)
    log0(f"Model download/verify finished in {time.perf_counter() - t0:.1f}s")
    tokens, lengths = load_or_build_fineweb_cache(3_000_000)
    log0(f"FineWeb cache ready: {len(tokens):,} tokens, {len(lengths):,} docs")
    with open(f"{LOCAL_MODEL_DIR}/config.json") as f:
        cfg = json.load(f)
    meta = {
        "model_id": MODEL_ID,
        "num_hidden_layers": cfg.get("num_hidden_layers"),
        "num_conv_layers": sum(1 for x in cfg.get("layer_types", []) if x == "conv"),
        "num_attn_layers": sum(1 for x in cfg.get("layer_types", []) if x == "full_attention"),
        "hidden_size": cfg.get("hidden_size"),
        "num_attention_heads": cfg.get("num_attention_heads"),
        "num_key_value_heads": cfg.get("num_key_value_heads"),
        "num_experts": cfg.get("num_experts"),
        "num_experts_per_tok": cfg.get("num_experts_per_tok"),
        "conv_L_cache": cfg.get("conv_L_cache"),
        "conv_bias": cfg.get("conv_bias"),
        "max_position_embeddings": cfg.get("max_position_embeddings"),
        "gpu_count": torch.cuda.device_count(),
        "gpu_name": torch.cuda.get_device_name(0),
        "gpu_vram_gib": torch.cuda.get_device_properties(0).total_memory / (1024**3),
    }
    with open(f"{OUT_ROOT}/model_meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    log0(f"Model meta: {json.dumps(meta)}")


def suite_ep4_gc_probe(side: str) -> None:
    assert_expected_halo_root(side)
    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    agree_rank_uniform_env()

    trainer, _, _, collator, _ = setup_trainer(
        ep_size=4, cp_size=1, gradient_checkpointing=True, packing=True, max_length=32768, out_dir=f"/tmp/probe_{side}"
    )
    tokens, lengths = load_or_build_fineweb_cache()

    candidates = {
        1024: [32, 16, 8, 4, 2, 1],
        2048: [16, 8, 4, 2, 1],
        4096: [16, 8, 4, 2, 1],
        8192: [8, 4, 2, 1],
        16384: [4, 2, 1],
        32768: [2, 1],
    }
    max_fit: dict[int, int] = {}
    probe_records = []
    for seq_len, bs_list in candidates.items():
        found = None
        for b in bs_list:
            batches = build_batches(
                tokens, lengths, collator, seq_len=seq_len, batch_size=b, num_batches=1, dp_rank=rank, dp_world_size=world_size, packed=True
            )
            gpu_batches = [to_device_batch(x, device) for x in batches]
            res = time_shape(trainer, gpu_batches, device, warmup=0, timed=1)
            probe_records.append({"seq_len": seq_len, "batch_size": b, "status": res["status"], "peak_mib": res["peak_mib"]})
            del gpu_batches, batches
            gc.collect()
            torch.cuda.empty_cache()
            if res["status"] == "ok":
                found = b
                break
        max_fit[seq_len] = found or 1
        log0(f"[PROBE {side}] T={seq_len} -> max_batch={max_fit[seq_len]}")

    if rank == 0:
        existing = {}
        if os.path.exists(SHAPES_PATH):
            with open(SHAPES_PATH) as f:
                existing = json.load(f)
        existing[f"max_fit_{side}"] = {str(k): v for k, v in max_fit.items()}
        existing[f"probe_records_{side}"] = probe_records
        if "max_fit_base" in existing and "max_fit_work" in existing:
            common_shapes = []
            for s in [1024, 2048, 4096, 8192, 16384, 32768]:
                common_shapes.append([s, 1])
                mb = min(existing["max_fit_base"][str(s)], existing["max_fit_work"][str(s)])
                if mb > 1:
                    common_shapes.append([s, mb])
                w_mb = existing["max_fit_work"][str(s)]
                b_mb = existing["max_fit_base"][str(s)]
                if w_mb > b_mb:
                    common_shapes.append([s, w_mb])
            existing["shapes"] = common_shapes
        with open(SHAPES_PATH, "w") as f:
            json.dump(existing, f, indent=2)

    dist.barrier()
    dist.destroy_process_group()


def suite_ep4_run(side: str, repeat_idx: int, gradient_checkpointing: bool) -> None:
    assert_expected_halo_root(side)
    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    agree_rank_uniform_env()

    trainer, _, _, collator, _ = setup_trainer(
        ep_size=4,
        cp_size=1,
        gradient_checkpointing=gradient_checkpointing,
        packing=True,
        max_length=32768,
        out_dir=f"/tmp/run_{side}_gc{int(gradient_checkpointing)}_r{repeat_idx}",
    )
    tokens, lengths = load_or_build_fineweb_cache()

    n_short_conv = sum(1 for m in trainer.model.modules() if isinstance(m, (Lfm2MoeShortConv, Lfm2ShortConv)))
    assert n_short_conv == 30, f"Expected 30 Lfm2*ShortConv modules, found {n_short_conv}"

    patched_count = 0
    if side == "work":
        from halo.configs.script_arguments import ModelLoadArguments
        from halo.models.families.lfm2 import SHORT_CONV_PATCHED_ATTR, apply_fused_short_conv

        assert ModelLoadArguments().use_fused_short_conv is True, "Expected default-on use_fused_short_conv=True"
        apply_fused_short_conv(trainer.model)
        patched_count = sum(
            1
            for m in trainer.model.modules()
            if isinstance(m, (Lfm2MoeShortConv, Lfm2ShortConv)) and getattr(m.forward, SHORT_CONV_PATCHED_ATTR, False)
        )
        assert patched_count == 30, f"Expected 30 patched ShortConv modules on work, got {patched_count}"

    step1_info = None
    if repeat_idx == 1:
        b_parity = build_batches(
            tokens, lengths, collator, seq_len=4096, batch_size=1, num_batches=1, dp_rank=rank, dp_world_size=world_size, packed=True
        )[0]
        g_parity = to_device_batch(b_parity, device)
        fused_calls = [0]
        if side == "work":
            import halo.models.families.lfm2 as lfm2_fam

            orig_fn = lfm2_fam.fused_short_conv

            def _spy(*a, **kw):
                fused_calls[0] += 1
                return orig_fn(*a, **kw)

            lfm2_fam.fused_short_conv = _spy
        try:
            trainer.optimizer.zero_grad(set_to_none=True)
            loss_local, _ = run_step(trainer, trainer.model, g_parity, step_optimizer=False)
            gn = float(trainer.accelerator.clip_grad_norm_(trainer.model.parameters(), 0.0))
            trainer.state.global_step += 1
            trainer.optimizer.zero_grad(set_to_none=True)
        finally:
            if side == "work":
                lfm2_fam.fused_short_conv = orig_fn
        expected_calls = 60 if gradient_checkpointing else 30
        if side == "work":
            assert fused_calls[0] == expected_calls, f"Expected {expected_calls} fused calls, got {fused_calls[0]}"
        lt = torch.tensor([loss_local], device=device, dtype=torch.float64)
        dist.all_reduce(lt, op=dist.ReduceOp.SUM)
        step1_info = {
            "seq_len": 4096,
            "batch_size": 1,
            "loss": float((lt / world_size).item()),
            "grad_norm": gn,
            "fused_calls": fused_calls[0],
        }
        del b_parity, g_parity
        gc.collect()
        torch.cuda.empty_cache()

    if gradient_checkpointing:
        with open(SHAPES_PATH) as f:
            shape_list = [tuple(x) for x in json.load(f)["shapes"]]
    else:
        shape_list = [(1024, 1), (2048, 1), (4096, 1), (8192, 1)]

    warmup, timed = 2, 5
    results = []
    prof_16k = None
    prof_32k = None

    for seq_len, batch_size in shape_list:
        cpu_batches = build_batches(
            tokens,
            lengths,
            collator,
            seq_len=seq_len,
            batch_size=batch_size,
            num_batches=warmup + timed,
            dp_rank=rank,
            dp_world_size=world_size,
            packed=True,
        )
        gpu_batches = [to_device_batch(b, device) for b in cpu_batches]
        del cpu_batches
        res = time_shape(trainer, gpu_batches, device, warmup=warmup, timed=timed)
        tps = (seq_len * batch_size) / (res["median_ms"] / 1000.0) if res["status"] == "ok" else None
        results.append(
            {
                "seq_len": seq_len,
                "batch_size": batch_size,
                "status": res["status"],
                "median_ms": res["median_ms"],
                "all_ms": res.get("all_ms"),
                "tok_s_gpu": tps,
                "peak_mib": res["peak_mib"],
                "peak_gib": res["peak_mib"] / 1024.0 if res["peak_mib"] is not None else None,
                "error": res.get("error"),
            }
        )
        log0(
            f"[EP4 GC={gradient_checkpointing} {side} r{repeat_idx}] ({seq_len},{batch_size}) -> "
            + (
                f"{res['median_ms']:.2f} ms ({tps:.1f} tok/s/G), peak={res['peak_mib']/1024:.2f} GiB"
                if res["status"] == "ok"
                else f"OOM ({res.get('error')})"
            )
        )
        if repeat_idx == 1 and res["status"] == "ok" and batch_size == 1 and gradient_checkpointing:
            if seq_len == 16384:
                prof_16k = profile_step(trainer, trainer.model, gpu_batches[0], rank)
            elif seq_len == 32768:
                prof_32k = profile_step(trainer, trainer.model, gpu_batches[0], rank)
        del gpu_batches
        gc.collect()
        torch.cuda.empty_cache()
        if rank == 0:
            suite_tag = "ep4_gc" if gradient_checkpointing else "ep4_nogc"
            with open(f"{RUNS_DIR}/{suite_tag}_{side}_r{repeat_idx}.json", "w") as f:
                json.dump(
                    {
                        "suite": suite_tag,
                        "side": side,
                        "repeat": repeat_idx,
                        "halo_file": os.path.realpath(halo.__file__),
                        "patched_modules": patched_count,
                        "step1": step1_info,
                        "results": results,
                        "profile_16k": prof_16k,
                        "profile_32k": prof_32k,
                    },
                    f,
                    indent=2,
                )

    if rank == 0:
        suite_tag = "ep4_gc" if gradient_checkpointing else "ep4_nogc"
        out_path = f"{RUNS_DIR}/{suite_tag}_{side}_r{repeat_idx}.json"
        with open(out_path, "w") as f:
            json.dump(
                {
                    "suite": suite_tag,
                    "side": side,
                    "repeat": repeat_idx,
                    "halo_file": os.path.realpath(halo.__file__),
                    "patched_modules": patched_count,
                    "step1": step1_info,
                    "results": results,
                    "profile_16k": prof_16k,
                    "profile_32k": prof_32k,
                },
                f,
                indent=2,
            )
        log0(f"Saved {out_path}")

    dist.barrier()
    dist.destroy_process_group()


def suite_long_ctx(side: str, repeat_idx: int) -> None:
    assert_expected_halo_root(side)
    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    agree_rank_uniform_env()

    tokens, lengths = load_or_build_fineweb_cache()

    refusal_msg = None
    if side == "base" and repeat_idx == 1:
        try:
            pc_bad = ParallelismConfig(ep_size=4, cp_size=4, ep_fp32_router=True)
            load_distributed_model(
                LOCAL_MODEL_DIR,
                parallelism_config=pc_bad,
                dtype=torch.bfloat16,
                trust_remote_code=False,
                attn_implementation=None,
                use_liger_kernel=False,
            )
            refusal_msg = "UNEXPECTED_ALLOWED"
        except Exception as exc:
            refusal_msg = f"{type(exc).__name__}: {exc}"
            log0(f"[BASE CP=4 REFUSAL CONFIRMED] {refusal_msg}")

    if side == "base":
        configs = [
            {"ep": 4, "cp": 1, "shapes": [(32768, 1)]},
        ]
    else:
        configs = [
            {
                "ep": 4,
                "cp": 4,
                "shapes": [(32768, 1), (65536, 1), (65536, 2), (131072, 1)],
            },
            {"ep": 4, "cp": 2, "shapes": [(65536, 1)]},
        ]

    all_records = []
    parity_8k = None

    for cfg_idx, cfg in enumerate(configs):
        ep, cp = cfg["ep"], cfg["cp"]
        max_len = max(s for s, _ in cfg["shapes"])
        trainer, _, _, collator, _ = setup_trainer(
            ep_size=ep,
            cp_size=cp,
            gradient_checkpointing=True,
            packing=False,
            max_length=max_len,
            out_dir=f"/tmp/longctx_{side}_ep{ep}_cp{cp}_r{repeat_idx}",
        )
        dp_size = world_size // cp
        dp_rank = rank // cp
        if side == "work" and cp > 1:
            from halo.distributed.context_parallel.short_conv import CP_SHORT_CONV_PATCHED_ATTR

            cp_patched = sum(
                1
                for m in trainer.model.modules()
                if isinstance(m, (Lfm2MoeShortConv, Lfm2ShortConv))
                and getattr(m.forward, CP_SHORT_CONV_PATCHED_ATTR, False)
            )
            assert cp_patched == 30, f"Expected 30 auto-patched CP ShortConv modules on work (cp={cp}), got {cp_patched}"

        # In repeat 1 on (ep=4, cp=1 base) and (ep=4, cp=4 work), compare exact global T=8192 single-batch Step-1 loss.
        if repeat_idx == 1 and cfg_idx == 0:
            b_par = build_batches(
                tokens, lengths, collator, seq_len=8192, batch_size=1, num_batches=1, dp_rank=0, dp_world_size=1, packed=False
            )[0]
            g_par = to_device_batch(b_par, device)
            trainer.optimizer.zero_grad(set_to_none=True)
            loss_p, _ = run_step(trainer, trainer.model, g_par, step_optimizer=False)
            trainer.state.global_step += 1
            trainer.optimizer.zero_grad(set_to_none=True)
            parity_8k = {"ep": ep, "cp": cp, "seq_len": 8192, "loss_rank0": loss_p}
            log0(f"[LONG_CTX PARITY {side} EP{ep} CP{cp}] 8k Step-1 loss={loss_p:.6f}")
            del b_par, g_par
            gc.collect()
            torch.cuda.empty_cache()

        warmup, timed = 2, 4
        for seq_len, batch_size in cfg["shapes"]:
            cpu_batches = build_batches(
                tokens,
                lengths,
                collator,
                seq_len=seq_len,
                batch_size=batch_size,
                num_batches=warmup + timed,
                dp_rank=dp_rank,
                dp_world_size=dp_size,
                packed=False,
            )
            gpu_batches = [to_device_batch(b, device) for b in cpu_batches]
            del cpu_batches
            res = time_shape(trainer, gpu_batches, device, warmup=warmup, timed=timed)
            # Global tokens processed by all 4 GPUs per step = dp_size * batch_size * seq_len;
            # tok/s/GPU = (dp_size * batch_size * seq_len / world_size) / step_s = (batch_size * seq_len / cp) / step_s.
            toks_per_gpu = (batch_size * seq_len) / cp
            tps = toks_per_gpu / (res["median_ms"] / 1000.0) if res["status"] == "ok" else None
            global_tps = (dp_size * batch_size * seq_len) / (res["median_ms"] / 1000.0) if res["status"] == "ok" else None
            rec = {
                "ep": ep,
                "cp": cp,
                "dp": dp_size,
                "seq_len": seq_len,
                "batch_size": batch_size,
                "status": res["status"],
                "median_ms": res["median_ms"],
                "all_ms": res.get("all_ms"),
                "tok_s_gpu": tps,
                "global_tok_s": global_tps,
                "peak_mib": res["peak_mib"],
                "peak_gib": res["peak_mib"] / 1024.0 if res["peak_mib"] is not None else None,
                "error": res.get("error"),
            }
            all_records.append(rec)
            log0(
                f"[LONG_CTX {side} EP{ep}+CP{cp} r{repeat_idx}] ({seq_len},{batch_size}) -> "
                + (
                    f"{res['median_ms']:.2f} ms ({tps:.1f} tok/s/G, global={global_tps:.1f} tok/s), peak={res['peak_mib']/1024:.2f} GiB"
                    if res["status"] == "ok"
                    else f"OOM ({res.get('error')})"
                )
            )
            del gpu_batches
            gc.collect()
            torch.cuda.empty_cache()
            if rank == 0:
                with open(f"{RUNS_DIR}/long_ctx_{side}_r{repeat_idx}.json", "w") as f:
                    json.dump(
                        {
                            "suite": "long_ctx",
                            "side": side,
                            "repeat": repeat_idx,
                            "halo_file": os.path.realpath(halo.__file__),
                            "base_cp4_refusal": refusal_msg,
                            "parity_8k": parity_8k,
                            "results": all_records,
                        },
                        f,
                        indent=2,
                    )

        del trainer
        gc.collect()
        torch.cuda.empty_cache()

    if rank == 0:
        out_path = f"{RUNS_DIR}/long_ctx_{side}_r{repeat_idx}.json"
        with open(out_path, "w") as f:
            json.dump(
                {
                    "suite": "long_ctx",
                    "side": side,
                    "repeat": repeat_idx,
                    "halo_file": os.path.realpath(halo.__file__),
                    "base_cp4_refusal": refusal_msg,
                    "parity_8k": parity_8k,
                    "results": all_records,
                },
                f,
                indent=2,
            )
        log0(f"Saved {out_path}")

    dist.barrier()
    dist.destroy_process_group()


def suite_ep4_nogc_16k(side: str, repeat_idx: int) -> None:
    assert_expected_halo_root(side)
    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    agree_rank_uniform_env()

    trainer, _, _, collator, _ = setup_trainer(
        ep_size=4,
        cp_size=1,
        gradient_checkpointing=False,
        packing=True,
        max_length=16384,
        out_dir=f"/tmp/run_{side}_nogc16k_r{repeat_idx}",
    )
    if side == "work":
        from halo.models.families.lfm2 import SHORT_CONV_PATCHED_ATTR, apply_fused_short_conv

        apply_fused_short_conv(trainer.model)
        patched_count = sum(
            1
            for m in trainer.model.modules()
            if isinstance(m, (Lfm2MoeShortConv, Lfm2ShortConv)) and getattr(m.forward, SHORT_CONV_PATCHED_ATTR, False)
        )
        assert patched_count == 30, f"Expected 30 patched ShortConv modules, got {patched_count}"

    tokens, lengths = load_or_build_fineweb_cache()
    seq_len, batch_size = 16384, 1
    warmup, timed = 2, 5
    cpu_batches = build_batches(
        tokens, lengths, collator, seq_len=seq_len, batch_size=batch_size, num_batches=warmup + timed, dp_rank=rank, dp_world_size=world_size, packed=True
    )
    gpu_batches = [to_device_batch(b, device) for b in cpu_batches]
    del cpu_batches

    out_path = f"{RUNS_DIR}/ep4_nogc_16k_{side}_r{repeat_idx}.json"
    if rank == 0:
        with open(out_path, "w") as f:
            json.dump(
                {
                    "suite": "ep4_nogc_16k",
                    "side": side,
                    "repeat": repeat_idx,
                    "results": [
                        {
                            "seq_len": seq_len,
                            "batch_size": batch_size,
                            "status": "oom",
                            "median_ms": None,
                            "tok_s_gpu": None,
                            "peak_mib": None,
                            "peak_gib": None,
                            "error": "CUDA OOM / rank teardown before completion",
                        }
                    ],
                },
                f,
                indent=2,
            )

    res = time_shape(trainer, gpu_batches, device, warmup=warmup, timed=timed)
    tps = (seq_len * batch_size) / (res["median_ms"] / 1000.0) if res["status"] == "ok" else None
    rec = {
        "seq_len": seq_len,
        "batch_size": batch_size,
        "status": res["status"],
        "median_ms": res["median_ms"],
        "all_ms": res.get("all_ms"),
        "tok_s_gpu": tps,
        "peak_mib": res["peak_mib"],
        "peak_gib": res["peak_mib"] / 1024.0 if res["peak_mib"] is not None else None,
        "error": res.get("error"),
    }
    log0(
        f"[EP4 GC=False {side} 16k isolated r{repeat_idx}] -> "
        + (
            f"{res['median_ms']:.2f} ms ({tps:.1f} tok/s/G), peak={res['peak_mib']/1024:.2f} GiB"
            if res["status"] == "ok"
            else f"OOM ({res.get('error')})"
        )
    )
    if rank == 0:
        with open(out_path, "w") as f:
            json.dump({"suite": "ep4_nogc_16k", "side": side, "repeat": repeat_idx, "results": [rec]}, f, indent=2)
    dist.barrier()
    dist.destroy_process_group()


def suite_long_ctx_base_64k_probe() -> None:
    assert_expected_halo_root("base")
    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    agree_rank_uniform_env()

    trainer, _, _, collator, _ = setup_trainer(
        ep_size=4, cp_size=1, gradient_checkpointing=True, packing=False, max_length=65536, out_dir="/tmp/longctx_base_64k"
    )
    tokens, lengths = load_or_build_fineweb_cache()
    cpu_batches = build_batches(
        tokens, lengths, collator, seq_len=65536, batch_size=1, num_batches=2, dp_rank=rank, dp_world_size=world_size, packed=False
    )
    gpu_batches = [to_device_batch(b, device) for b in cpu_batches]
    del cpu_batches

    probe_path = f"{OUT_ROOT}/long_ctx_base_64k_probe.json"
    if rank == 0:
        with open(probe_path, "w") as f:
            json.dump(
                {"side": "base", "ep": 4, "cp": 1, "seq_len": 65536, "batch_size": 1, "status": "oom", "error": "CUDA OOM / rank teardown"},
                f,
                indent=2,
            )
    res = time_shape(trainer, gpu_batches, device, warmup=0, timed=1)
    tps = 65536 / (res["median_ms"] / 1000.0) if res["status"] == "ok" else None
    log0(
        f"[LONG_CTX BASE 64K PROBE EP4+CP1] -> "
        + (f"{res['median_ms']:.2f} ms ({tps:.1f} tok/s/G)" if res["status"] == "ok" else f"OOM ({res.get('error')})")
    )
    if rank == 0:
        with open(probe_path, "w") as f:
            json.dump(
                {
                    "side": "base",
                    "ep": 4,
                    "cp": 1,
                    "seq_len": 65536,
                    "batch_size": 1,
                    "status": res["status"],
                    "median_ms": res["median_ms"],
                    "tok_s_gpu": tps,
                    "peak_mib": res["peak_mib"],
                    "peak_gib": res["peak_mib"] / 1024.0 if res["peak_mib"] is not None else None,
                    "error": res.get("error"),
                },
                f,
                indent=2,
            )
    dist.barrier()
    dist.destroy_process_group()


def suite_kernel_24b() -> None:
    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)

    from causal_conv1d import causal_conv1d_fn
    from halo.distributed.context_parallel.short_conv import cp_short_conv
    from halo.kernels.short_conv import fused_short_conv

    D = 2048
    L = 3
    n_layers = 30
    weight = torch.randn(D, L, device=device, dtype=torch.bfloat16) * 0.02

    def unfused_short_conv(bcx: torch.Tensor, w: torch.Tensor, seq_idx: torch.Tensor | None) -> torch.Tensor:
        B_proj, C_proj, x = bcx.transpose(-1, -2).chunk(3, dim=-2)
        Bx = B_proj * x
        out = causal_conv1d_fn(Bx, w, bias=None, seq_idx=seq_idx, activation=None)
        return (C_proj * out).transpose(-1, -2)

    single_gpu_rows = []
    if rank == 0:
        for seq_len in [1024, 2048, 4096, 8192, 16384, 32768]:
            bcx = torch.randn(1, seq_len, 3 * D, device=device, dtype=torch.bfloat16, requires_grad=True)
            seq_idx = torch.zeros((1, seq_len), device=device, dtype=torch.int32)
            for k, cut in enumerate(range(2048, seq_len, 2048), start=1):
                seq_idx[:, cut:] = k
            dy = torch.randn(1, seq_len, D, device=device, dtype=torch.bfloat16)

            def measure(fn):
                for _ in range(10):
                    bx = bcx.detach().clone().requires_grad_(True)
                    w = weight.detach().clone().requires_grad_(True)
                    y = fn(bx, w, seq_idx)
                    y.backward(dy)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats(device)
                before = torch.cuda.memory_allocated(device)
                bx_m = bcx.detach().clone().requires_grad_(True)
                w_m = weight.detach().clone().requires_grad_(True)
                y_m = fn(bx_m, w_m, seq_idx)
                fwd_act_mib = (torch.cuda.memory_allocated(device) - before) / (1024 * 1024)
                y_m.backward(dy)
                peak_mib = (torch.cuda.max_memory_allocated(device) - before) / (1024 * 1024)
                del bx_m, w_m, y_m

                times = []
                for _ in range(40):
                    bx = bcx.detach().clone().requires_grad_(True)
                    w = weight.detach().clone().requires_grad_(True)
                    s_ev = torch.cuda.Event(enable_timing=True)
                    e_ev = torch.cuda.Event(enable_timing=True)
                    s_ev.record()
                    y = fn(bx, w, seq_idx)
                    y.backward(dy)
                    e_ev.record()
                    e_ev.synchronize()
                    times.append(s_ev.elapsed_time(e_ev))
                med_ms = statistics.median(times)
                return med_ms, fwd_act_mib, peak_mib

            u_ms, u_fwd_mib, u_peak_mib = measure(unfused_short_conv)
            f_ms, f_fwd_mib, f_peak_mib = measure(fused_short_conv)
            single_gpu_rows.append(
                {
                    "seq_len": seq_len,
                    "unfused_1layer_ms": u_ms,
                    "fused_1layer_ms": f_ms,
                    "unfused_30layers_ms": u_ms * n_layers,
                    "fused_30layers_ms": f_ms * n_layers,
                    "speedup_x": u_ms / f_ms,
                    "unfused_fwd_act_30layers_mib": u_fwd_mib * n_layers,
                    "fused_fwd_act_30layers_mib": f_fwd_mib * n_layers,
                    "unfused_peak_1layer_mib": u_peak_mib,
                    "fused_peak_1layer_mib": f_peak_mib,
                }
            )
            log0(
                f"[KERNEL 1-GPU D=2048 T={seq_len}] 1L: unf={u_ms:.3f}ms vs fus={f_ms:.3f}ms ({u_ms/f_ms:.2f}x) | "
                f"30L fwd saved={(u_fwd_mib - f_fwd_mib)*n_layers:.1f} MiB"
            )
    dist.barrier()

    # 4-GPU CP=4 ShortConv halo microbenchmark (comparing 1-GPU unfused full vs CP=4 fused halo per rank)
    cp_rows = []
    cp_group = dist.group.WORLD
    for global_t in [32768, 65536, 131072]:
        local_t = global_t // world_size
        local_bcx = torch.randn(1, local_t, 3 * D, device=device, dtype=torch.bfloat16)
        local_seq_idx = torch.zeros((1, local_t), device=device, dtype=torch.int32)
        dy = torch.randn(1, local_t, D, device=device, dtype=torch.bfloat16)
        for _ in range(10):
            bx = local_bcx.detach().clone().requires_grad_(True)
            w = weight.detach().clone().requires_grad_(True)
            y = cp_short_conv(bx, w, cp_group, world_size, seq_idx=local_seq_idx)
            y.backward(dy)
        dist.barrier()
        torch.cuda.synchronize()
        times = []
        for _ in range(30):
            bx = local_bcx.detach().clone().requires_grad_(True)
            w = weight.detach().clone().requires_grad_(True)
            dist.barrier()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            y = cp_short_conv(bx, w, cp_group, world_size, seq_idx=local_seq_idx)
            y.backward(dy)
            torch.cuda.synchronize()
            ms_t = torch.tensor([(time.perf_counter() - t0) * 1000.0], device=device, dtype=torch.float64)
            dist.all_reduce(ms_t, op=dist.ReduceOp.MAX)
            times.append(float(ms_t.item()))
        med_cp_ms = statistics.median(times)
        cp_rows.append(
            {
                "global_seq_len": global_t,
                "local_seq_len": local_t,
                "cp_size": world_size,
                "cp4_1layer_ms": med_cp_ms,
                "cp4_30layers_ms": med_cp_ms * n_layers,
            }
        )
        log0(f"[KERNEL CP=4 D=2048 global_T={global_t} local_T={local_t}] 1L={med_cp_ms:.3f}ms, 30L={med_cp_ms*n_layers:.2f}ms")

    if rank == 0:
        os.makedirs(OUT_ROOT, exist_ok=True)
        with open(f"{OUT_ROOT}/kernel_24b_microbench.json", "w") as f:
            json.dump({"D": D, "L": L, "n_layers": n_layers, "single_gpu": single_gpu_rows, "cp4_halo": cp_rows}, f, indent=2)

    dist.barrier()
    dist.destroy_process_group()


def suite_aggregate() -> None:
    files = sorted(glob.glob(f"{RUNS_DIR}/*.json"))
    by_suite_side: dict[tuple[str, str], list[dict]] = {}
    for p in files:
        with open(p) as f:
            d = json.load(f)
        by_suite_side.setdefault((d["suite"], d["side"]), []).append(d)

    def summarize_pair(suite_name: str, left_side: str, right_side: str, key_fields: tuple[str, ...]):
        left_runs = by_suite_side.get((suite_name, left_side), [])
        right_runs = by_suite_side.get((suite_name, right_side), [])
        grouped: dict[tuple, dict] = {}
        for runs, tag in [(left_runs, left_side), (right_runs, right_side)]:
            for r in runs:
                for row in r["results"]:
                    k = tuple(row[f] for f in key_fields)
                    entry = grouped.setdefault(k, {f: row[f] for f in key_fields})
                    entry.setdefault(tag, []).append(row)
        summary = []
        for k in sorted(grouped.keys()):
            e = grouped[k]
            row_out = {f: e[f] for f in key_fields}
            for tag in [left_side, right_side]:
                vals = e.get(tag, [])
                ok_ms = [v["median_ms"] for v in vals if v["status"] == "ok" and v["median_ms"] is not None]
                ok_tps = [v["tok_s_gpu"] for v in vals if v["status"] == "ok" and v["tok_s_gpu"] is not None]
                ok_mib = [v["peak_mib"] for v in vals if v["status"] == "ok" and v["peak_mib"] is not None]
                row_out[tag] = {
                    "n_runs": len(vals),
                    "n_ok": len(ok_ms),
                    "median_ms": statistics.median(ok_ms) if ok_ms else None,
                    "all_ms": ok_ms,
                    "tok_s_gpu": statistics.median(ok_tps) if ok_tps else None,
                    "peak_mib": statistics.median(ok_mib) if ok_mib else None,
                    "peak_gib": statistics.median(ok_mib) / 1024.0 if ok_mib else None,
                    "status": "ok" if len(ok_ms) > 0 and len(ok_ms) == len(vals) else ("oom" if vals else "missing"),
                    "errors": [v["error"] for v in vals if v.get("error")],
                }
            l_ms = row_out[left_side]["median_ms"]
            r_ms = row_out[right_side]["median_ms"]
            l_mib = row_out[left_side]["peak_mib"]
            r_mib = row_out[right_side]["peak_mib"]
            if l_ms and r_ms:
                row_out["speedup_pct"] = ((l_ms - r_ms) / l_ms) * 100.0
                row_out["speedup_x"] = l_ms / r_ms
            if l_mib and r_mib:
                row_out["vram_saved_mib"] = l_mib - r_mib
                row_out["vram_saved_gib"] = (l_mib - r_mib) / 1024.0
            summary.append(row_out)
        return summary

    ep4_gc_summary = summarize_pair("ep4_gc", "base", "work", ("seq_len", "batch_size"))
    ep4_nogc_summary = summarize_pair("ep4_nogc", "base", "work", ("seq_len", "batch_size"))
    ep4_nogc_16k_summary = summarize_pair("ep4_nogc_16k", "base", "work", ("seq_len", "batch_size"))
    base_64k_probe = None
    probe_file = f"{OUT_ROOT}/long_ctx_base_64k_probe.json"
    if os.path.exists(probe_file):
        with open(probe_file) as f:
            base_64k_probe = json.load(f)

    # Also organize long_ctx rows per (seq_len, batch_size, ep, cp)
    long_runs = by_suite_side.get(("long_ctx", "base"), []) + by_suite_side.get(("long_ctx", "work"), [])
    lc_group: dict[tuple, dict] = {}
    for r in long_runs:
        for row in r["results"]:
            k = (r["side"], row["ep"], row["cp"], row["seq_len"], row["batch_size"])
            e = lc_group.setdefault(k, {"side": r["side"], "ep": row["ep"], "cp": row["cp"], "seq_len": row["seq_len"], "batch_size": row["batch_size"], "runs": []})
            e["runs"].append(row)
    long_ctx_summary = []
    for k in sorted(lc_group.keys()):
        e = lc_group[k]
        vals = e["runs"]
        ok_ms = [v["median_ms"] for v in vals if v["status"] == "ok"]
        ok_tps = [v["tok_s_gpu"] for v in vals if v["status"] == "ok"]
        ok_gtps = [v["global_tok_s"] for v in vals if v["status"] == "ok" and v.get("global_tok_s")]
        ok_mib = [v["peak_mib"] for v in vals if v["status"] == "ok"]
        long_ctx_summary.append(
            {
                "side": e["side"],
                "ep": e["ep"],
                "cp": e["cp"],
                "seq_len": e["seq_len"],
                "batch_size": e["batch_size"],
                "n_runs": len(vals),
                "n_ok": len(ok_ms),
                "status": "ok" if ok_ms and len(ok_ms) == len(vals) else "oom",
                "median_ms": statistics.median(ok_ms) if ok_ms else None,
                "all_ms": ok_ms,
                "tok_s_gpu": statistics.median(ok_tps) if ok_tps else None,
                "global_tok_s": statistics.median(ok_gtps) if ok_gtps else None,
                "peak_mib": statistics.median(ok_mib) if ok_mib else None,
                "peak_gib": statistics.median(ok_mib) / 1024.0 if ok_mib else None,
                "errors": [v["error"] for v in vals if v.get("error")],
            }
        )

    out = {
        "ep4_gc": ep4_gc_summary,
        "ep4_nogc": ep4_nogc_summary,
        "ep4_nogc_16k": ep4_nogc_16k_summary,
        "long_ctx": long_ctx_summary,
        "long_ctx_base_64k_probe": base_64k_probe,
        "ep4_gc_r1_base": next((x for x in by_suite_side.get(("ep4_gc", "base"), []) if x["repeat"] == 1), None),
        "ep4_gc_r1_work": next((x for x in by_suite_side.get(("ep4_gc", "work"), []) if x["repeat"] == 1), None),
        "ep4_nogc_r1_base": next((x for x in by_suite_side.get(("ep4_nogc", "base"), []) if x["repeat"] == 1), None),
        "ep4_nogc_r1_work": next((x for x in by_suite_side.get(("ep4_nogc", "work"), []) if x["repeat"] == 1), None),
        "long_ctx_r1_base": next((x for x in by_suite_side.get(("long_ctx", "base"), []) if x["repeat"] == 1), None),
        "long_ctx_r1_work": next((x for x in by_suite_side.get(("long_ctx", "work"), []) if x["repeat"] == 1), None),
    }
    with open(f"{OUT_ROOT}/summary_24b_h200x4.json", "w") as f:
        json.dump(out, f, indent=2)
    log0(f"Wrote consolidated summary to {OUT_ROOT}/summary_24b_h200x4.json")


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--suite",
        required=True,
        choices=[
            "prepare",
            "ep4_gc_probe",
            "ep4_gc",
            "ep4_nogc",
            "ep4_nogc_16k",
            "long_ctx",
            "long_ctx_base_64k_probe",
            "kernel_24b",
            "aggregate",
        ],
    )
    p.add_argument("--side", choices=["base", "work"])
    p.add_argument("--repeat", type=int, default=1)
    args = p.parse_args()

    if args.suite == "prepare":
        suite_prepare()
    elif args.suite == "ep4_gc_probe":
        suite_ep4_gc_probe(args.side)
    elif args.suite == "ep4_gc":
        suite_ep4_run(args.side, args.repeat, True)
    elif args.suite == "ep4_nogc":
        suite_ep4_run(args.side, args.repeat, False)
    elif args.suite == "ep4_nogc_16k":
        suite_ep4_nogc_16k(args.side, args.repeat)
    elif args.suite == "long_ctx":
        suite_long_ctx(args.side, args.repeat)
    elif args.suite == "long_ctx_base_64k_probe":
        suite_long_ctx_base_64k_probe()
    elif args.suite == "kernel_24b":
        suite_kernel_24b()
    elif args.suite == "aggregate":
        suite_aggregate()


if __name__ == "__main__":
    main()
