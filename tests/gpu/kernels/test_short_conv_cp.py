#!/usr/bin/env python
"""2-GPU Context Parallelism parity tests for 2-token halo-exchanged ShortConv."""

import os

import torch
import torch.distributed as dist

from halo.distributed.context_parallel.short_conv import cp_short_conv
from halo.kernels.short_conv import fused_short_conv, warm_fused_short_conv
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err

_TOL = {
    torch.float32: (1e-5, 1e-5),
    torch.bfloat16: (1e-3, 1e-3),
}
# Each rank casts its BF16 dw chunk before all_reduce(SUM), which adds up to ~1 BF16 ULP vs single-rank FP32 sum.
_DW_TOL = {
    torch.float32: (1e-5, 1e-5),
    torch.bfloat16: (2e-2, 1e-2),
}


def _assert_close(label: str, actual: torch.Tensor, ref: torch.Tensor, tol: tuple[float, float]) -> None:
    atol, rel_bound = tol
    max_diff = (actual.double() - ref.double()).abs().max().item()
    rel = fro_rel_err(actual, ref)
    assert max_diff <= atol and rel <= rel_bound, (
        f"{label}: max_diff={max_diff:.3e} (atol={atol:.3e}), fro_rel={rel:.3e} (bound={rel_bound:.3e})"
    )


def _check_cp_parity(
    label: str,
    *,
    ctx,
    cp_group: dist.ProcessGroup,
    B: int,
    T: int,
    D: int,
    dtype: torch.dtype,
    seq_idx: torch.Tensor | None,
    seed: int,
) -> None:
    assert T % ctx.world_size == 0
    chunk = T // ctx.world_size
    start = ctx.rank * chunk
    end = start + chunk

    gen = torch.Generator(device=ctx.device).manual_seed(seed)
    bcx_full = torch.randn((B, T, 3 * D), generator=gen, device=ctx.device, dtype=dtype) * 0.5
    weight_full = torch.randn((D, 3), generator=gen, device=ctx.device, dtype=dtype) * 0.5
    dy_full = torch.randn((B, T, D), generator=gen, device=ctx.device, dtype=dtype) * 0.5

    # CP=1 reference on full sequence.
    bcx_ref = bcx_full.detach().clone().requires_grad_(True)
    w_ref = weight_full.detach().clone().requires_grad_(True)
    y_ref = fused_short_conv(bcx_ref, w_ref, seq_idx=seq_idx)
    y_ref.backward(dy_full)

    # CP=2 chunked execution with 2-token P2P halo exchange.
    bcx_local = bcx_full[:, start:end].detach().clone().requires_grad_(True)
    w_local = weight_full.detach().clone().requires_grad_(True)
    seq_local = seq_idx[:, start:end].contiguous() if seq_idx is not None else None
    y_local = cp_short_conv(bcx_local, w_local, cp_group, ctx.world_size, seq_idx=seq_local)
    y_local.backward(dy_full[:, start:end])

    dw_sum = w_local.grad.detach().float()
    dist.all_reduce(dw_sum, op=dist.ReduceOp.SUM, group=cp_group)

    _assert_close(f"{label} ({dtype}) rank={ctx.rank} y", y_local.detach(), y_ref[:, start:end].detach(), _TOL[dtype])
    _assert_close(
        f"{label} ({dtype}) rank={ctx.rank} dbcx",
        bcx_local.grad.detach(),
        bcx_ref.grad[:, start:end].detach(),
        _TOL[dtype],
    )
    _assert_close(f"{label} ({dtype}) dw_sum", dw_sum.to(dtype), w_ref.grad.detach(), _DW_TOL[dtype])
    ctx.barrier()


def _seam_seq_idx(B: int, T: int, cut: int, device: torch.device) -> torch.Tensor:
    row0 = (torch.arange(T, device=device, dtype=torch.int32) >= cut).to(torch.int32)
    if B == 1:
        return row0.unsqueeze(0)
    # Row 1 packs a second boundary on the other side of the seam plus a 2-token doc.
    row1 = torch.zeros(T, device=device, dtype=torch.int32)
    for c in sorted({max(1, cut - 2), min(T - 1, cut + 1)}):
        row1[c:] += 1
    return torch.stack([row0, row1], dim=0)


def test_cp_short_conv_parity(ctx, cp_group: dist.ProcessGroup, dtype: torch.dtype) -> None:
    B, T, D = 2, 130, 130
    half = T // 2  # T_local = 65 -> exercises tile boundary at t=64 with lookahead onto right halo.

    _check_cp_parity(
        "continuous_none",
        ctx=ctx,
        cp_group=cp_group,
        B=B,
        T=T,
        D=D,
        dtype=dtype,
        seq_idx=None,
        seed=100,
    )
    _check_cp_parity(
        "continuous_seq0",
        ctx=ctx,
        cp_group=cp_group,
        B=B,
        T=T,
        D=D,
        dtype=dtype,
        seq_idx=torch.zeros((B, T), device=ctx.device, dtype=torch.int32),
        seed=101,
    )
    for tag, cut in (("on_seam", half), ("before_seam", half - 1), ("after_seam", half + 1)):
        _check_cp_parity(
            f"packed_{tag}",
            ctx=ctx,
            cp_group=cp_group,
            B=B,
            T=T,
            D=D,
            dtype=dtype,
            seq_idx=_seam_seq_idx(B, T, cut, ctx.device),
            seed=200 + cut,
        )
    # Minimum valid local chunk length (T_local = 2) with multi-tile D.
    _check_cp_parity(
        "min_chunk_t2",
        ctx=ctx,
        cp_group=cp_group,
        B=2,
        T=4,
        D=256,
        dtype=dtype,
        seq_idx=torch.zeros((2, 4), device=ctx.device, dtype=torch.int32),
        seed=300,
    )


def test_short_chunk_guard(ctx, cp_group: dist.ProcessGroup) -> None:
    bcx = torch.randn((1, 1, 3 * 64), device=ctx.device, dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn((64, 3), device=ctx.device, dtype=torch.bfloat16, requires_grad=True)
    try:
        cp_short_conv(bcx, w, cp_group, ctx.world_size)
    except ValueError as exc:
        assert "local chunk length >= 2" in str(exc)
    else:
        raise AssertionError("expected ValueError when T_local < 2 under cp_size > 1")
    ctx.barrier()


@gpu_test_main(exact_world_size=2, prefix="short_conv_cp", partial_state=False)
def run(ctx) -> dict:
    assert os.environ.get("CAUSAL_CONV1D_DETERMINISTIC") == "1"
    cp_group = dist.group.WORLD
    checks: dict[str, bool] = {}
    for dtype in (torch.float32, torch.bfloat16):
        warm_fused_short_conv(dtype, ctx.device, include_halos=True)
        record_check(
            checks,
            f"cp_short_conv_parity[{dtype}]",
            lambda dt=dtype: test_cp_short_conv_parity(ctx, cp_group, dt),
        )
    record_check(checks, "short_chunk_guard", lambda: test_short_chunk_guard(ctx, cp_group))
    return {"checks": checks}


if __name__ == "__main__":
    run()
