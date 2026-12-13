"""Fused token-major Triton kernels for 3-tap document-isolated ShortConv (B * x -> causal conv -> C * h)."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

SHORT_CONV_KERNEL_SIZE = 3
_SUPPORTED_DTYPES = (torch.float32, torch.bfloat16, torch.float16)
_BLOCK_T = 64
_BLOCK_D = 128


@triton.jit
def _load_bx_product(bcx_ptr, row_offset, d_offs, d_mask, D, row_valid):
    mask = row_valid & d_mask
    b_val = tl.load(bcx_ptr + row_offset + d_offs, mask=mask, other=0.0).to(tl.float32)
    x_val = tl.load(bcx_ptr + row_offset + 2 * D + d_offs, mask=mask, other=0.0).to(tl.float32)
    return b_val * x_val


@triton.jit
def _short_conv_fwd_kernel(
    bcx_ptr,
    w_ptr,
    seq_idx_ptr,
    y_ptr,
    B,
    T,
    D,
    stride_bcx_b,
    stride_bcx_t,
    stride_y_b,
    stride_y_t,
    stride_seq_b,
    HAS_SEQ_IDX: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_d = tl.program_id(0)
    pid_t = tl.program_id(1)
    pid_b = tl.program_id(2).to(tl.int64)

    d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    d_mask = d_offs < D
    t_start = pid_t * BLOCK_T
    t_end = tl.minimum(t_start + BLOCK_T, T)

    bcx_base = pid_b * stride_bcx_b
    y_base = pid_b * stride_y_b
    seq_base = pid_b * stride_seq_b
    stride_bcx_t_64 = stride_bcx_t.to(tl.int64)
    stride_y_t_64 = stride_y_t.to(tl.int64)

    w_offs = d_offs * 3
    w0 = tl.load(w_ptr + w_offs, mask=d_mask, other=0.0).to(tl.float32)
    w1 = tl.load(w_ptr + w_offs + 1, mask=d_mask, other=0.0).to(tl.float32)
    w2 = tl.load(w_ptr + w_offs + 2, mask=d_mask, other=0.0).to(tl.float32)

    t_m2 = tl.maximum(t_start - 2, 0).to(tl.int64)
    t_m1 = tl.maximum(t_start - 1, 0).to(tl.int64)
    u_m2 = _load_bx_product(bcx_ptr, bcx_base + t_m2 * stride_bcx_t_64, d_offs, d_mask, D, t_start >= 2)
    u_m1 = _load_bx_product(bcx_ptr, bcx_base + t_m1 * stride_bcx_t_64, d_offs, d_mask, D, t_start >= 1)

    if HAS_SEQ_IDX:
        s_m2 = tl.load(seq_idx_ptr + seq_base + t_m2, mask=t_start >= 2, other=0).to(tl.int32)
        s_m1 = tl.load(seq_idx_ptr + seq_base + t_m1, mask=t_start >= 1, other=0).to(tl.int32)
    else:
        s_m2 = tl.full((), 0, dtype=tl.int32)
        s_m1 = tl.full((), 0, dtype=tl.int32)

    out_dtype = y_ptr.dtype.element_ty
    for t in range(t_start, t_end):
        t64 = tl.full((), t, dtype=tl.int64)
        row_bcx = bcx_base + t64 * stride_bcx_t_64
        b_cur = tl.load(bcx_ptr + row_bcx + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        c_cur = tl.load(bcx_ptr + row_bcx + D + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        x_cur = tl.load(bcx_ptr + row_bcx + 2 * D + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        u_cur = b_cur * x_cur

        if HAS_SEQ_IDX:
            s_cur = tl.load(seq_idx_ptr + seq_base + t64).to(tl.int32)
            m0 = (t >= 2) & (s_m2 == s_cur)
            m1 = (t >= 1) & (s_m1 == s_cur)
            s_m2 = s_m1
            s_m1 = s_cur
        else:
            m0 = t >= 2
            m1 = t >= 1

        h = w2 * u_cur + tl.where(m1, w1 * u_m1, 0.0) + tl.where(m0, w0 * u_m2, 0.0)
        tl.store(y_ptr + y_base + t64 * stride_y_t_64 + d_offs, (c_cur * h).to(out_dtype), mask=d_mask)

        u_m2 = u_m1
        u_m1 = u_cur


@triton.jit
def _load_lookahead(
    bcx_ptr,
    dy_ptr,
    seq_idx_ptr,
    bcx_base,
    y_base,
    seq_base,
    stride_bcx_t,
    stride_y_t,
    d_offs,
    d_mask,
    D,
    t,
    T,
    HAS_SEQ_IDX: tl.constexpr,
):
    valid = t < T
    t_safe = tl.minimum(t, T - 1).to(tl.int64)
    mask = valid & d_mask
    dy = tl.load(dy_ptr + y_base + t_safe * stride_y_t + d_offs, mask=mask, other=0.0).to(tl.float32)
    c = tl.load(bcx_ptr + bcx_base + t_safe * stride_bcx_t + D + d_offs, mask=mask, other=0.0).to(tl.float32)
    dh = dy * c
    if HAS_SEQ_IDX:
        s = tl.load(seq_idx_ptr + seq_base + t_safe, mask=valid, other=0).to(tl.int32)
    else:
        s = tl.full((), 0, dtype=tl.int32)
    return dy, dh, s


@triton.jit
def _short_conv_bwd_kernel(
    bcx_ptr,
    w_ptr,
    seq_idx_ptr,
    dy_ptr,
    dbcx_ptr,
    dw_partials_ptr,
    B,
    T,
    D,
    num_t_tiles,
    stride_bcx_b,
    stride_bcx_t,
    stride_y_b,
    stride_y_t,
    stride_seq_b,
    HAS_SEQ_IDX: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_d = tl.program_id(0)
    pid_t = tl.program_id(1)
    pid_b = tl.program_id(2).to(tl.int64)

    d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    d_mask = d_offs < D
    t_start = pid_t * BLOCK_T
    t_end = tl.minimum(t_start + BLOCK_T, T)

    bcx_base = pid_b * stride_bcx_b
    y_base = pid_b * stride_y_b
    seq_base = pid_b * stride_seq_b
    stride_bcx_t_64 = stride_bcx_t.to(tl.int64)
    stride_y_t_64 = stride_y_t.to(tl.int64)

    w_offs = d_offs * 3
    w0 = tl.load(w_ptr + w_offs, mask=d_mask, other=0.0).to(tl.float32)
    w1 = tl.load(w_ptr + w_offs + 1, mask=d_mask, other=0.0).to(tl.float32)
    w2 = tl.load(w_ptr + w_offs + 2, mask=d_mask, other=0.0).to(tl.float32)

    t_m2 = tl.maximum(t_start - 2, 0).to(tl.int64)
    t_m1 = tl.maximum(t_start - 1, 0).to(tl.int64)
    u_m2 = _load_bx_product(bcx_ptr, bcx_base + t_m2 * stride_bcx_t_64, d_offs, d_mask, D, t_start >= 2)
    u_m1 = _load_bx_product(bcx_ptr, bcx_base + t_m1 * stride_bcx_t_64, d_offs, d_mask, D, t_start >= 1)

    if HAS_SEQ_IDX:
        s_m2 = tl.load(seq_idx_ptr + seq_base + t_m2, mask=t_start >= 2, other=0).to(tl.int32)
        s_m1 = tl.load(seq_idx_ptr + seq_base + t_m1, mask=t_start >= 1, other=0).to(tl.int32)
    else:
        s_m2 = tl.full((), 0, dtype=tl.int32)
        s_m1 = tl.full((), 0, dtype=tl.int32)

    dy_0, dh_0, s_0 = _load_lookahead(
        bcx_ptr,
        dy_ptr,
        seq_idx_ptr,
        bcx_base,
        y_base,
        seq_base,
        stride_bcx_t_64,
        stride_y_t_64,
        d_offs,
        d_mask,
        D,
        t_start,
        T,
        HAS_SEQ_IDX,
    )
    dy_1, dh_1, s_1 = _load_lookahead(
        bcx_ptr,
        dy_ptr,
        seq_idx_ptr,
        bcx_base,
        y_base,
        seq_base,
        stride_bcx_t_64,
        stride_y_t_64,
        d_offs,
        d_mask,
        D,
        t_start + 1,
        T,
        HAS_SEQ_IDX,
    )

    dw0_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    dw1_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    dw2_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    out_dtype = dbcx_ptr.dtype.element_ty

    for t in range(t_start, t_end):
        t64 = tl.full((), t, dtype=tl.int64)
        row_bcx = bcx_base + t64 * stride_bcx_t_64
        b_t = tl.load(bcx_ptr + row_bcx + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        x_t = tl.load(bcx_ptr + row_bcx + 2 * D + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        u_t = b_t * x_t

        if HAS_SEQ_IDX:
            m0_t = (t >= 2) & (s_m2 == s_0)
            m1_t = (t >= 1) & (s_m1 == s_0)
        else:
            m0_t = t >= 2
            m1_t = t >= 1

        u_m2_eff = tl.where(m0_t, u_m2, 0.0)
        u_m1_eff = tl.where(m1_t, u_m1, 0.0)
        h_t = w0 * u_m2_eff + w1 * u_m1_eff + w2 * u_t

        dC_t = dy_0 * h_t
        dw0_acc += dh_0 * u_m2_eff
        dw1_acc += dh_0 * u_m1_eff
        dw2_acc += dh_0 * u_t

        dy_2, dh_2, s_2 = _load_lookahead(
            bcx_ptr,
            dy_ptr,
            seq_idx_ptr,
            bcx_base,
            y_base,
            seq_base,
            stride_bcx_t_64,
            stride_y_t_64,
            d_offs,
            d_mask,
            D,
            t + 2,
            T,
            HAS_SEQ_IDX,
        )

        if HAS_SEQ_IDX:
            m1_next = (t + 1 < T) & (s_1 == s_0)
            m0_next2 = (t + 2 < T) & (s_2 == s_0)
        else:
            m1_next = t + 1 < T
            m0_next2 = t + 2 < T

        du_t = w2 * dh_0 + tl.where(m1_next, w1 * dh_1, 0.0) + tl.where(m0_next2, w0 * dh_2, 0.0)
        dB_t = du_t * x_t
        dx_t = du_t * b_t

        tl.store(dbcx_ptr + row_bcx + d_offs, dB_t.to(out_dtype), mask=d_mask)
        tl.store(dbcx_ptr + row_bcx + D + d_offs, dC_t.to(out_dtype), mask=d_mask)
        tl.store(dbcx_ptr + row_bcx + 2 * D + d_offs, dx_t.to(out_dtype), mask=d_mask)

        u_m2 = u_m1
        u_m1 = u_t
        s_m2 = s_m1
        s_m1 = s_0
        dy_0 = dy_1
        dh_0 = dh_1
        s_0 = s_1
        dy_1 = dy_2
        dh_1 = dh_2
        s_1 = s_2

    tile_idx = pid_b * num_t_tiles + pid_t
    dw_base = tile_idx * D * 3 + w_offs
    tl.store(dw_partials_ptr + dw_base, dw0_acc, mask=d_mask)
    tl.store(dw_partials_ptr + dw_base + 1, dw1_acc, mask=d_mask)
    tl.store(dw_partials_ptr + dw_base + 2, dw2_acc, mask=d_mask)


class _FusedShortConv(torch.autograd.Function):
    @staticmethod
    def forward(ctx, bcx: torch.Tensor, weight: torch.Tensor, seq_idx: torch.Tensor | None) -> torch.Tensor:
        if bcx.ndim != 3:
            raise ValueError(f"fused_short_conv expects 3D bcx [B, T, 3*D], got shape {tuple(bcx.shape)}")
        if weight.ndim != 2 or weight.shape[1] != SHORT_CONV_KERNEL_SIZE:
            raise ValueError(
                f"fused_short_conv expects weight [D, {SHORT_CONV_KERNEL_SIZE}], got shape {tuple(weight.shape)}"
            )
        B, T, width = bcx.shape
        D = weight.shape[0]
        if width != 3 * D:
            raise ValueError(f"fused_short_conv expects bcx width {3 * D}, got {width}")
        if not bcx.is_cuda or not weight.is_cuda:
            raise ValueError("fused_short_conv requires CUDA tensors")
        if bcx.dtype not in _SUPPORTED_DTYPES:
            raise ValueError(f"fused_short_conv supports {_SUPPORTED_DTYPES}, got {bcx.dtype}")

        has_seq_idx = seq_idx is not None
        if has_seq_idx:
            if (
                not seq_idx.is_cuda
                or seq_idx.shape != (B, T)
                or seq_idx.dtype.is_floating_point
                or seq_idx.dtype == torch.bool
            ):
                raise ValueError(
                    f"fused_short_conv expects integer CUDA seq_idx of shape {(B, T)}, "
                    f"got {seq_idx.dtype} {tuple(seq_idx.shape)} on {seq_idx.device}"
                )
            seq_idx = seq_idx.to(torch.int32).contiguous()

        bcx = bcx.contiguous()
        weight_dtype = weight.dtype
        weight_cast = weight.to(bcx.dtype).contiguous()
        y = torch.empty((B, T, D), dtype=bcx.dtype, device=bcx.device)

        if B > 0 and T > 0 and D > 0:
            grid = (triton.cdiv(D, _BLOCK_D), triton.cdiv(T, _BLOCK_T), B)
            _short_conv_fwd_kernel[grid](
                bcx,
                weight_cast,
                seq_idx if has_seq_idx else bcx,
                y,
                B,
                T,
                D,
                bcx.stride(0),
                bcx.stride(1),
                y.stride(0),
                y.stride(1),
                seq_idx.stride(0) if has_seq_idx else 0,
                HAS_SEQ_IDX=has_seq_idx,
                BLOCK_T=_BLOCK_T,
                BLOCK_D=_BLOCK_D,
            )

        # Save only (bcx, weight, seq_idx); B*x and conv_out are recomputed in backward.
        ctx.save_for_backward(bcx, weight_cast, seq_idx)
        ctx.weight_dtype = weight_dtype
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, dy: torch.Tensor):
        bcx, weight, seq_idx = ctx.saved_tensors
        B, T, _ = bcx.shape
        D = weight.shape[0]
        has_seq_idx = seq_idx is not None

        if B == 0 or T == 0 or D == 0:
            dbcx = torch.zeros_like(bcx) if ctx.needs_input_grad[0] else None
            dweight = (
                torch.zeros((D, SHORT_CONV_KERNEL_SIZE), dtype=ctx.weight_dtype, device=weight.device)
                if ctx.needs_input_grad[1]
                else None
            )
            return dbcx, dweight, None

        dy = dy.contiguous()
        dbcx = torch.empty_like(bcx)
        num_t_tiles = triton.cdiv(T, _BLOCK_T)
        # Per-tile partial sums avoid FP32 atomic contention and keep backward bitwise deterministic.
        dw_partials = torch.empty((B * num_t_tiles, D, SHORT_CONV_KERNEL_SIZE), dtype=torch.float32, device=bcx.device)
        grid = (triton.cdiv(D, _BLOCK_D), num_t_tiles, B)
        _short_conv_bwd_kernel[grid](
            bcx,
            weight,
            seq_idx if has_seq_idx else bcx,
            dy,
            dbcx,
            dw_partials,
            B,
            T,
            D,
            num_t_tiles,
            bcx.stride(0),
            bcx.stride(1),
            dy.stride(0),
            dy.stride(1),
            seq_idx.stride(0) if has_seq_idx else 0,
            HAS_SEQ_IDX=has_seq_idx,
            BLOCK_T=_BLOCK_T,
            BLOCK_D=_BLOCK_D,
        )

        dbcx_out = dbcx if ctx.needs_input_grad[0] else None
        dweight = dw_partials.sum(dim=0).to(ctx.weight_dtype) if ctx.needs_input_grad[1] else None
        return dbcx_out, dweight, None


def fused_short_conv(bcx: torch.Tensor, weight: torch.Tensor, seq_idx: torch.Tensor | None = None) -> torch.Tensor:
    """Compute ``C * causal_conv1d(B * x, weight, seq_idx)`` directly from token-major ``[B, T, 3 * D]`` ``bcx``."""
    return _FusedShortConv.apply(bcx, weight, seq_idx)


def warm_fused_short_conv(dtype: torch.dtype, device: torch.device) -> None:
    """Compile forward and backward Triton variants (with and without ``seq_idx``) at load time."""
    if device.type != "cuda" or dtype not in _SUPPORTED_DTYPES:
        return
    with torch.inference_mode(False), torch.enable_grad():
        for use_seq_idx in (False, True):
            bcx = torch.zeros((1, 4, 3 * 16), dtype=dtype, device=device, requires_grad=True)
            weight = torch.zeros((16, SHORT_CONV_KERNEL_SIZE), dtype=dtype, device=device, requires_grad=True)
            seq_idx = torch.zeros((1, 4), dtype=torch.int32, device=device) if use_seq_idx else None
            out = fused_short_conv(bcx, weight, seq_idx=seq_idx)
            torch.autograd.grad(out, (bcx, weight), torch.ones_like(out))
