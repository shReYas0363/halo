#!/usr/bin/env python
"""Fused token-major ShortConv kernel tests: FP32/BF16 parity against exact FP64 math and unfused ``causal_conv1d_fn``,
packed ``seq_idx`` tile boundaries, edge shapes (1/2-token docs, non-multiple T, T=0), LoRA gradient flow, bitwise
determinism, and post-forward activation memory savings."""

import os

import torch
from causal_conv1d import causal_conv1d_fn

from halo.kernels.short_conv import fused_short_conv, warm_fused_short_conv
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err
from tests.common.rank_log import log

_TOL = {
    torch.float32: (1e-5, 1e-5),
    torch.bfloat16: (2e-2, 2e-2),
}


def _reference_short_conv_fp64(bcx: torch.Tensor, weight: torch.Tensor, seq_idx: torch.Tensor | None) -> torch.Tensor:
    bcx64 = bcx.double()
    w64 = weight.double()
    B, T, width = bcx64.shape
    D = width // 3
    b_t, c_t, x_t = bcx64.split(D, dim=-1)
    u = b_t * x_t
    if T == 0:
        return torch.empty((B, 0, D), dtype=torch.float64, device=bcx.device)
    u_m1 = torch.cat([torch.zeros((B, 1, D), dtype=torch.float64, device=bcx.device), u[:, :-1]], dim=1)
    pad2 = min(2, T)
    u_m2 = torch.cat([torch.zeros((B, pad2, D), dtype=torch.float64, device=bcx.device), u[:, : T - pad2]], dim=1)
    if seq_idx is not None:
        s = seq_idx.to(torch.int64)
        s_m1 = torch.cat([torch.full((B, 1), -1, dtype=torch.int64, device=bcx.device), s[:, :-1]], dim=1)
        s_m2 = torch.cat([torch.full((B, pad2), -1, dtype=torch.int64, device=bcx.device), s[:, : T - pad2]], dim=1)
        u_m1 = torch.where((s_m1 == s).unsqueeze(-1), u_m1, 0.0)
        u_m2 = torch.where((s_m2 == s).unsqueeze(-1), u_m2, 0.0)
    h = w64[:, 2] * u + w64[:, 1] * u_m1 + w64[:, 0] * u_m2
    return c_t * h


def _unfused_short_conv(bcx: torch.Tensor, weight: torch.Tensor, seq_idx: torch.Tensor | None) -> torch.Tensor:
    bcx_t = bcx.transpose(-1, -2)
    b_t, c_t, x_t = bcx_t.chunk(3, dim=-2)
    u = b_t * x_t
    h = causal_conv1d_fn(u, weight.to(u.dtype), bias=None, seq_idx=seq_idx)
    return (c_t * h).transpose(-1, -2).contiguous()


def _run_vjp(fn, bcx: torch.Tensor, weight: torch.Tensor, dy: torch.Tensor, seq_idx: torch.Tensor | None):
    bcx_in = bcx.detach().clone().requires_grad_(True)
    w_in = weight.detach().clone().requires_grad_(True)
    out = fn(bcx_in, w_in, seq_idx)
    out.backward(dy.to(out.dtype))
    return out.detach(), bcx_in.grad.detach(), w_in.grad.detach()


def _assert_close(label: str, actual: torch.Tensor, ref: torch.Tensor, dtype: torch.dtype) -> None:
    atol, rel_bound = _TOL[dtype]
    max_diff = (actual.double() - ref.double()).abs().max().item()
    rel = fro_rel_err(actual, ref)
    assert max_diff <= atol or rel <= rel_bound, (
        f"{label} ({dtype}): max_diff={max_diff:.3e} (atol={atol:.3e}), fro_rel={rel:.3e} (bound={rel_bound:.3e})"
    )


def _check_parity_case(
    label: str,
    B: int,
    T: int,
    D: int,
    dtype: torch.dtype,
    seq_idx: torch.Tensor | None,
    seed: int = 0,
) -> None:
    gen = torch.Generator(device="cuda").manual_seed(seed)
    bcx = torch.randn((B, T, 3 * D), generator=gen, device="cuda", dtype=dtype) * 0.5
    weight = torch.randn((D, 3), generator=gen, device="cuda", dtype=dtype) * 0.5
    dy = torch.randn((B, T, D), generator=gen, device="cuda", dtype=dtype) * 0.5

    ref_y, ref_dbcx, ref_dw = _run_vjp(_reference_short_conv_fp64, bcx.double(), weight.double(), dy.double(), seq_idx)
    fused_y, fused_dbcx, fused_dw = _run_vjp(fused_short_conv, bcx, weight, dy, seq_idx)

    _assert_close(f"{label} y vs fp64", fused_y, ref_y, dtype)
    _assert_close(f"{label} dbcx vs fp64", fused_dbcx, ref_dbcx, dtype)
    _assert_close(f"{label} dw vs fp64", fused_dw, ref_dw, dtype)

    if T > 0 and D % 8 == 0:
        stock_y, stock_dbcx, stock_dw = _run_vjp(_unfused_short_conv, bcx, weight, dy, seq_idx)
        _assert_close(f"{label} y vs stock", fused_y, stock_y, dtype)
        _assert_close(f"{label} dbcx vs stock", fused_dbcx, stock_dbcx, dtype)
        _assert_close(f"{label} dw vs stock", fused_dw, stock_dw, dtype)


def test_deterministic_env_set() -> None:
    assert os.environ.get("CAUSAL_CONV1D_DETERMINISTIC") == "1", (
        f"expected CAUSAL_CONV1D_DETERMINISTIC=1, got {os.environ.get('CAUSAL_CONV1D_DETERMINISTIC')!r}"
    )


def test_single_doc_and_non_multiple_shapes(dtype: torch.dtype) -> None:
    for idx, (B, T, D) in enumerate(
        (
            (1, 1, 64),
            (1, 2, 130),
            (1, 3, 256),
            (2, 63, 130),
            (2, 64, 64),
            (2, 65, 130),
            (1, 130, 256),
            (2, 193, 130),
            (1, 257, 2048),
        )
    ):
        _check_parity_case(f"single[{B},{T},{D}]", B, T, D, dtype, seq_idx=None, seed=100 + idx)


def _tile_edge_seq_idx(B: int, T: int) -> torch.Tensor:
    # Boundaries at 62, 63, 64, 65, 66, 127, 128, 129, plus 1-token and 2-token docs.
    cuts = [1, 2, 4, 62, 63, 64, 65, 66, 68, 70, 127, 128, 129, 131]
    row = torch.zeros(T, dtype=torch.int32, device="cuda")
    for cut in cuts:
        if cut < T:
            row[cut:] += 1
    if B == 1:
        return row.unsqueeze(0)
    row2 = torch.zeros(T, dtype=torch.int32, device="cuda")
    for t in range(1, T):
        # Mix of 1-token and 2-token docs.
        row2[t] = row2[t - 1] + (1 if t % 3 in (1, 2) else 0)
    return torch.stack([row, row2], dim=0)


def test_packed_seq_idx_tile_edges(dtype: torch.dtype) -> None:
    for idx, (B, T, D) in enumerate(((1, 135, 130), (2, 135, 136), (2, 193, 256), (1, 257, 2048))):
        seq_idx = _tile_edge_seq_idx(B, T)
        _check_parity_case(f"tile_edges[{B},{T},{D}]", B, T, D, dtype, seq_idx=seq_idx, seed=200 + idx)

    one_tok = torch.arange(130, dtype=torch.int32, device="cuda").unsqueeze(0).expand(2, -1).contiguous()
    _check_parity_case("one_tok_docs", 2, 130, 130, dtype, seq_idx=one_tok, seed=301)

    two_tok = (torch.arange(130, dtype=torch.int32, device="cuda") // 2).unsqueeze(0).expand(2, -1).contiguous()
    _check_parity_case("two_tok_docs", 2, 130, 130, dtype, seq_idx=two_tok, seed=302)


def test_empty_sequence_t0() -> None:
    for dtype in (torch.float32, torch.bfloat16):
        bcx = torch.empty((2, 0, 3 * 128), device="cuda", dtype=dtype, requires_grad=True)
        weight = torch.randn((128, 3), device="cuda", dtype=dtype, requires_grad=True)
        for seq_idx in (None, torch.empty((2, 0), device="cuda", dtype=torch.int32)):
            out = fused_short_conv(bcx, weight, seq_idx=seq_idx)
            assert out.shape == (2, 0, 128) and out.dtype == dtype
            bcx.grad = None
            weight.grad = None
            out.backward(torch.empty_like(out))
            assert bcx.grad.shape == bcx.shape and torch.equal(bcx.grad, torch.zeros_like(bcx))
            assert weight.grad.shape == weight.shape and torch.equal(weight.grad, torch.zeros_like(weight))


def test_frozen_weight_lora_grad_flow() -> None:
    gen = torch.Generator(device="cuda").manual_seed(400)
    bcx = (torch.randn((2, 70, 3 * 128), generator=gen, device="cuda", dtype=torch.bfloat16) * 0.5).requires_grad_(
        True
    )
    weight = (torch.randn((128, 3), generator=gen, device="cuda", dtype=torch.bfloat16) * 0.5).requires_grad_(False)
    dy = torch.randn((2, 70, 128), generator=gen, device="cuda", dtype=torch.bfloat16) * 0.5
    seq_idx = _tile_edge_seq_idx(2, 70)

    out = fused_short_conv(bcx, weight, seq_idx=seq_idx)
    out.backward(dy)
    assert weight.grad is None
    assert bcx.grad is not None and bcx.grad.abs().sum().item() > 0

    ref_y, ref_dbcx, _ = _run_vjp(_reference_short_conv_fp64, bcx.double(), weight.double(), dy.double(), seq_idx)
    _assert_close("frozen_weight y", out.detach(), ref_y, torch.bfloat16)
    _assert_close("frozen_weight dbcx", bcx.grad.detach(), ref_dbcx, torch.bfloat16)


def test_bitwise_repeatable() -> None:
    gen = torch.Generator(device="cuda").manual_seed(500)
    bcx = torch.randn((2, 193, 3 * 256), generator=gen, device="cuda", dtype=torch.bfloat16) * 0.5
    weight = torch.randn((256, 3), generator=gen, device="cuda", dtype=torch.bfloat16) * 0.5
    dy = torch.randn((2, 193, 256), generator=gen, device="cuda", dtype=torch.bfloat16) * 0.5
    seq_idx = _tile_edge_seq_idx(2, 193)

    y1, dbcx1, dw1 = _run_vjp(fused_short_conv, bcx, weight, dy, seq_idx)
    y2, dbcx2, dw2 = _run_vjp(fused_short_conv, bcx, weight, dy, seq_idx)
    assert torch.equal(y1, y2)
    assert torch.equal(dbcx1, dbcx2)
    assert torch.equal(dw1, dw2)


def test_post_forward_memory_lower_than_unfused() -> None:
    B, T, D = 1, 8192, 2048
    gen = torch.Generator(device="cuda").manual_seed(600)
    bcx = (torch.randn((B, T, 3 * D), generator=gen, device="cuda", dtype=torch.bfloat16) * 0.5).requires_grad_(True)
    weight = (torch.randn((D, 3), generator=gen, device="cuda", dtype=torch.bfloat16) * 0.5).requires_grad_(True)
    seq_idx = _tile_edge_seq_idx(B, T)

    warm_fused_short_conv(torch.bfloat16, bcx.device)
    # Warm unfused path so one-time allocations settle before measuring.
    warm_out = _unfused_short_conv(bcx, weight, seq_idx)
    warm_out.sum().backward()
    del warm_out
    bcx.grad = None
    weight.grad = None

    def _measure_post_fwd(fn):
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()
        out = fn(bcx, weight, seq_idx)
        torch.cuda.synchronize()
        delta = torch.cuda.memory_allocated() - before
        out.sum().backward()
        del out
        bcx.grad = None
        weight.grad = None
        torch.cuda.synchronize()
        return delta

    unfused_bytes = _measure_post_fwd(_unfused_short_conv)
    fused_bytes = _measure_post_fwd(fused_short_conv)
    saved_mib = (unfused_bytes - fused_bytes) / (1024**2)
    log(
        f"  post_forward_mem (B={B}, T={T}, D={D}, bf16): "
        f"unfused={unfused_bytes / (1024**2):.1f} MiB, fused={fused_bytes / (1024**2):.1f} MiB, "
        f"saved={saved_mib:.1f} MiB"
    )
    assert fused_bytes < unfused_bytes * 0.65, (
        f"expected >=35% post-forward memory drop, got unfused={unfused_bytes}, fused={fused_bytes}"
    )


@gpu_test_main(exact_world_size=1, prefix="short_conv_kernels", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "deterministic_env", test_deterministic_env_set)
    for dtype in (torch.float32, torch.bfloat16):
        record_check(checks, f"single_doc[{dtype}]", lambda dt=dtype: test_single_doc_and_non_multiple_shapes(dt))
        record_check(checks, f"packed_seq_idx[{dtype}]", lambda dt=dtype: test_packed_seq_idx_tile_edges(dt))
    record_check(checks, "empty_t0", test_empty_sequence_t0)
    record_check(checks, "frozen_weight_lora", test_frozen_weight_lora_grad_flow)
    record_check(checks, "bitwise_repeatable", test_bitwise_repeatable)
    record_check(checks, "post_forward_memory", test_post_forward_memory_lower_than_unfused)
    return {"checks": checks}


if __name__ == "__main__":
    run()
