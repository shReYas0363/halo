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
    left_halo_ptr,
    left_seq_idx_ptr,
    y_ptr,
    B,
    T,
    D,
    stride_bcx_b,
    stride_bcx_t,
    stride_y_b,
    stride_y_t,
    stride_seq_b,
    stride_lh_b,
    stride_lh_t,
    stride_ls_b,
    HAS_SEQ_IDX: tl.constexpr,
    HAS_LEFT_HALO: tl.constexpr,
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
    lh_base = pid_b * stride_lh_b
    ls_base = pid_b * stride_ls_b
    stride_bcx_t_64 = stride_bcx_t.to(tl.int64)
    stride_y_t_64 = stride_y_t.to(tl.int64)
    stride_lh_t_64 = stride_lh_t.to(tl.int64)

    w_offs = d_offs * 3
    w0 = tl.load(w_ptr + w_offs, mask=d_mask, other=0.0).to(tl.float32)
    w1 = tl.load(w_ptr + w_offs + 1, mask=d_mask, other=0.0).to(tl.float32)
    w2 = tl.load(w_ptr + w_offs + 2, mask=d_mask, other=0.0).to(tl.float32)

    t_m2 = tl.maximum(t_start - 2, 0).to(tl.int64)
    t_m1 = tl.maximum(t_start - 1, 0).to(tl.int64)
    if HAS_LEFT_HALO:
        from_halo = pid_t == 0
        from_local = pid_t > 0
        u_m2_local = _load_bx_product(bcx_ptr, bcx_base + t_m2 * stride_bcx_t_64, d_offs, d_mask, D, from_local)
        u_m1_local = _load_bx_product(bcx_ptr, bcx_base + t_m1 * stride_bcx_t_64, d_offs, d_mask, D, from_local)
        u_m2_halo = tl.load(left_halo_ptr + lh_base + d_offs, mask=from_halo & d_mask, other=0.0).to(tl.float32)
        u_m1_halo = tl.load(
            left_halo_ptr + lh_base + stride_lh_t_64 + d_offs, mask=from_halo & d_mask, other=0.0
        ).to(tl.float32)
        u_m2 = tl.where(from_halo, u_m2_halo, u_m2_local)
        u_m1 = tl.where(from_halo, u_m1_halo, u_m1_local)
        if HAS_SEQ_IDX:
            s_m2_local = tl.load(seq_idx_ptr + seq_base + t_m2, mask=from_local, other=0).to(tl.int32)
            s_m1_local = tl.load(seq_idx_ptr + seq_base + t_m1, mask=from_local, other=0).to(tl.int32)
            s_m2_halo = tl.load(left_seq_idx_ptr + ls_base, mask=from_halo, other=0).to(tl.int32)
            s_m1_halo = tl.load(left_seq_idx_ptr + ls_base + 1, mask=from_halo, other=0).to(tl.int32)
            s_m2 = tl.where(from_halo, s_m2_halo, s_m2_local)
            s_m1 = tl.where(from_halo, s_m1_halo, s_m1_local)
        else:
            s_m2 = tl.full((), 0, dtype=tl.int32)
            s_m1 = tl.full((), 0, dtype=tl.int32)
    else:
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
            m0 = (s_m2 == s_cur) if HAS_LEFT_HALO else ((t >= 2) & (s_m2 == s_cur))
            m1 = (s_m1 == s_cur) if HAS_LEFT_HALO else ((t >= 1) & (s_m1 == s_cur))
            s_m2 = s_m1
            s_m1 = s_cur
        else:
            m0 = True if HAS_LEFT_HALO else (t >= 2)
            m1 = True if HAS_LEFT_HALO else (t >= 1)

        if HAS_LEFT_HALO and not HAS_SEQ_IDX:
            h = w2 * u_cur + w1 * u_m1 + w0 * u_m2
        else:
            h = w2 * u_cur + tl.where(m1, w1 * u_m1, 0.0) + tl.where(m0, w0 * u_m2, 0.0)
        tl.store(y_ptr + y_base + t64 * stride_y_t_64 + d_offs, (c_cur * h).to(out_dtype), mask=d_mask)

        u_m2 = u_m1
        u_m1 = u_cur


@triton.jit
def _load_lookahead(
    bcx_ptr,
    dy_ptr,
    seq_idx_ptr,
    right_dh_ptr,
    right_seq_idx_ptr,
    bcx_base,
    y_base,
    seq_base,
    rh_base,
    rs_base,
    stride_bcx_t,
    stride_y_t,
    stride_rh_t,
    d_offs,
    d_mask,
    D,
    t,
    T,
    HAS_SEQ_IDX: tl.constexpr,
    HAS_RIGHT_HALO: tl.constexpr,
):
    in_local = t < T
    t_safe = tl.minimum(t, T - 1).to(tl.int64)
    mask = in_local & d_mask
    dy = tl.load(dy_ptr + y_base + t_safe * stride_y_t + d_offs, mask=mask, other=0.0).to(tl.float32)
    c = tl.load(bcx_ptr + bcx_base + t_safe * stride_bcx_t + D + d_offs, mask=mask, other=0.0).to(tl.float32)
    dh_local = dy * c
    if HAS_SEQ_IDX:
        s_local = tl.load(seq_idx_ptr + seq_base + t_safe, mask=in_local, other=0).to(tl.int32)
    else:
        s_local = tl.full((), 0, dtype=tl.int32)

    if HAS_RIGHT_HALO:
        in_halo = (t >= T) & (t < T + 2)
        h_idx = tl.minimum(tl.maximum(t - T, 0), 1).to(tl.int64)
        dh_halo = tl.load(right_dh_ptr + rh_base + h_idx * stride_rh_t + d_offs, mask=in_halo & d_mask, other=0.0).to(
            tl.float32
        )
        dh = tl.where(in_local, dh_local, dh_halo)
        if HAS_SEQ_IDX:
            s_halo = tl.load(right_seq_idx_ptr + rs_base + h_idx, mask=in_halo, other=0).to(tl.int32)
            s = tl.where(in_local, s_local, s_halo)
        else:
            s = s_local
        return dy, dh, s
    return dy, dh_local, s_local


@triton.jit
def _short_conv_bwd_kernel(
    bcx_ptr,
    w_ptr,
    seq_idx_ptr,
    dy_ptr,
    left_halo_ptr,
    left_seq_idx_ptr,
    right_dh_ptr,
    right_seq_idx_ptr,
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
    stride_lh_b,
    stride_lh_t,
    stride_ls_b,
    stride_rh_b,
    stride_rh_t,
    stride_rs_b,
    HAS_SEQ_IDX: tl.constexpr,
    HAS_LEFT_HALO: tl.constexpr,
    HAS_RIGHT_HALO: tl.constexpr,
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
    lh_base = pid_b * stride_lh_b
    ls_base = pid_b * stride_ls_b
    rh_base = pid_b * stride_rh_b
    rs_base = pid_b * stride_rs_b
    stride_bcx_t_64 = stride_bcx_t.to(tl.int64)
    stride_y_t_64 = stride_y_t.to(tl.int64)
    stride_lh_t_64 = stride_lh_t.to(tl.int64)
    stride_rh_t_64 = stride_rh_t.to(tl.int64)

    w_offs = d_offs * 3
    w0 = tl.load(w_ptr + w_offs, mask=d_mask, other=0.0).to(tl.float32)
    w1 = tl.load(w_ptr + w_offs + 1, mask=d_mask, other=0.0).to(tl.float32)
    w2 = tl.load(w_ptr + w_offs + 2, mask=d_mask, other=0.0).to(tl.float32)

    t_m2 = tl.maximum(t_start - 2, 0).to(tl.int64)
    t_m1 = tl.maximum(t_start - 1, 0).to(tl.int64)
    if HAS_LEFT_HALO:
        from_halo = pid_t == 0
        from_local = pid_t > 0
        u_m2_local = _load_bx_product(bcx_ptr, bcx_base + t_m2 * stride_bcx_t_64, d_offs, d_mask, D, from_local)
        u_m1_local = _load_bx_product(bcx_ptr, bcx_base + t_m1 * stride_bcx_t_64, d_offs, d_mask, D, from_local)
        u_m2_halo = tl.load(left_halo_ptr + lh_base + d_offs, mask=from_halo & d_mask, other=0.0).to(tl.float32)
        u_m1_halo = tl.load(
            left_halo_ptr + lh_base + stride_lh_t_64 + d_offs, mask=from_halo & d_mask, other=0.0
        ).to(tl.float32)
        u_m2 = tl.where(from_halo, u_m2_halo, u_m2_local)
        u_m1 = tl.where(from_halo, u_m1_halo, u_m1_local)
        if HAS_SEQ_IDX:
            s_m2_local = tl.load(seq_idx_ptr + seq_base + t_m2, mask=from_local, other=0).to(tl.int32)
            s_m1_local = tl.load(seq_idx_ptr + seq_base + t_m1, mask=from_local, other=0).to(tl.int32)
            s_m2_halo = tl.load(left_seq_idx_ptr + ls_base, mask=from_halo, other=0).to(tl.int32)
            s_m1_halo = tl.load(left_seq_idx_ptr + ls_base + 1, mask=from_halo, other=0).to(tl.int32)
            s_m2 = tl.where(from_halo, s_m2_halo, s_m2_local)
            s_m1 = tl.where(from_halo, s_m1_halo, s_m1_local)
        else:
            s_m2 = tl.full((), 0, dtype=tl.int32)
            s_m1 = tl.full((), 0, dtype=tl.int32)
    else:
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
        right_dh_ptr,
        right_seq_idx_ptr,
        bcx_base,
        y_base,
        seq_base,
        rh_base,
        rs_base,
        stride_bcx_t_64,
        stride_y_t_64,
        stride_rh_t_64,
        d_offs,
        d_mask,
        D,
        t_start,
        T,
        HAS_SEQ_IDX,
        HAS_RIGHT_HALO,
    )
    dy_1, dh_1, s_1 = _load_lookahead(
        bcx_ptr,
        dy_ptr,
        seq_idx_ptr,
        right_dh_ptr,
        right_seq_idx_ptr,
        bcx_base,
        y_base,
        seq_base,
        rh_base,
        rs_base,
        stride_bcx_t_64,
        stride_y_t_64,
        stride_rh_t_64,
        d_offs,
        d_mask,
        D,
        t_start + 1,
        T,
        HAS_SEQ_IDX,
        HAS_RIGHT_HALO,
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

        if HAS_LEFT_HALO and not HAS_SEQ_IDX:
            u_m2_eff = u_m2
            u_m1_eff = u_m1
        else:
            if HAS_SEQ_IDX:
                m0_t = (s_m2 == s_0) if HAS_LEFT_HALO else ((t >= 2) & (s_m2 == s_0))
                m1_t = (s_m1 == s_0) if HAS_LEFT_HALO else ((t >= 1) & (s_m1 == s_0))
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
            right_dh_ptr,
            right_seq_idx_ptr,
            bcx_base,
            y_base,
            seq_base,
            rh_base,
            rs_base,
            stride_bcx_t_64,
            stride_y_t_64,
            stride_rh_t_64,
            d_offs,
            d_mask,
            D,
            t + 2,
            T,
            HAS_SEQ_IDX,
            HAS_RIGHT_HALO,
        )

        if HAS_RIGHT_HALO and not HAS_SEQ_IDX:
            du_t = w2 * dh_0 + w1 * dh_1 + w0 * dh_2
        else:
            if HAS_SEQ_IDX:
                m1_next = (s_1 == s_0) if HAS_RIGHT_HALO else ((t + 1 < T) & (s_1 == s_0))
                m0_next2 = (s_2 == s_0) if HAS_RIGHT_HALO else ((t + 2 < T) & (s_2 == s_0))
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


def _validate_short_conv_inputs(bcx: torch.Tensor, weight: torch.Tensor, seq_idx: torch.Tensor | None) -> int:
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
    if seq_idx is not None and (
        not seq_idx.is_cuda or seq_idx.shape != (B, T) or seq_idx.dtype.is_floating_point or seq_idx.dtype == torch.bool
    ):
        raise ValueError(
            f"fused_short_conv expects integer CUDA seq_idx of shape {(B, T)}, "
            f"got {seq_idx.dtype} {tuple(seq_idx.shape)} on {seq_idx.device}"
        )
    return D


def _validate_halo(
    name: str,
    halo: torch.Tensor | None,
    halo_seq_idx: torch.Tensor | None,
    *,
    B: int,
    D: int,
    has_seq_idx: bool,
    device: torch.device,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    if halo is None:
        return None, None
    expected_shape = (B, SHORT_CONV_KERNEL_SIZE - 1, D)
    if not halo.is_cuda or halo.device != device or halo.shape != expected_shape or halo.dtype != torch.float32:
        raise ValueError(
            f"fused_short_conv expects float32 CUDA {name} of shape {expected_shape} on {device}, "
            f"got {halo.dtype} {tuple(halo.shape)} on {halo.device}"
        )
    halo = halo.contiguous()
    if has_seq_idx:
        seq_shape = (B, SHORT_CONV_KERNEL_SIZE - 1)
        if (
            halo_seq_idx is None
            or not halo_seq_idx.is_cuda
            or halo_seq_idx.device != device
            or halo_seq_idx.shape != seq_shape
            or halo_seq_idx.dtype.is_floating_point
            or halo_seq_idx.dtype == torch.bool
        ):
            raise ValueError(f"fused_short_conv expects integer CUDA seq_idx for {name} with shape {seq_shape}")
        halo_seq_idx = halo_seq_idx.to(torch.int32).contiguous()
    else:
        halo_seq_idx = None
    return halo, halo_seq_idx


def launch_short_conv_fwd(
    bcx: torch.Tensor,
    weight: torch.Tensor,
    seq_idx: torch.Tensor | None = None,
    *,
    left_halo: torch.Tensor | None = None,
    left_seq_idx: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Run the fused token-major forward kernel with an optional 2-token left boundary halo."""
    D = _validate_short_conv_inputs(bcx, weight, seq_idx)
    B, T, _ = bcx.shape
    has_seq_idx = seq_idx is not None
    seq_idx_i32 = seq_idx.to(torch.int32).contiguous() if has_seq_idx else None
    left_halo, left_seq_idx = _validate_halo(
        "left_halo", left_halo, left_seq_idx, B=B, D=D, has_seq_idx=has_seq_idx, device=bcx.device
    )

    bcx = bcx.contiguous()
    weight_cast = weight.to(bcx.dtype).contiguous()
    y = torch.empty((B, T, D), dtype=bcx.dtype, device=bcx.device)

    has_left_halo = left_halo is not None
    if B > 0 and T > 0 and D > 0:
        grid = (triton.cdiv(D, _BLOCK_D), triton.cdiv(T, _BLOCK_T), B)
        _short_conv_fwd_kernel[grid](
            bcx,
            weight_cast,
            seq_idx_i32 if has_seq_idx else bcx,
            left_halo if has_left_halo else bcx,
            left_seq_idx if (has_left_halo and has_seq_idx) else bcx,
            y,
            B,
            T,
            D,
            bcx.stride(0),
            bcx.stride(1),
            y.stride(0),
            y.stride(1),
            seq_idx_i32.stride(0) if has_seq_idx else 0,
            left_halo.stride(0) if has_left_halo else 0,
            left_halo.stride(1) if has_left_halo else 0,
            left_seq_idx.stride(0) if (has_left_halo and has_seq_idx) else 0,
            HAS_SEQ_IDX=has_seq_idx,
            HAS_LEFT_HALO=has_left_halo,
            BLOCK_T=_BLOCK_T,
            BLOCK_D=_BLOCK_D,
        )
    return y, bcx, weight_cast, seq_idx_i32


def launch_short_conv_bwd(
    bcx: torch.Tensor,
    weight: torch.Tensor,
    dy: torch.Tensor,
    seq_idx: torch.Tensor | None = None,
    *,
    weight_dtype: torch.dtype,
    needs_bcx_grad: bool = True,
    needs_weight_grad: bool = True,
    left_halo: torch.Tensor | None = None,
    left_seq_idx: torch.Tensor | None = None,
    right_dh: torch.Tensor | None = None,
    right_seq_idx: torch.Tensor | None = None,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Run the fused token-major backward kernel with optional left/right 2-token boundary halos."""
    B, T, _ = bcx.shape
    D = weight.shape[0]
    has_seq_idx = seq_idx is not None
    if B == 0 or T == 0 or D == 0:
        dbcx = torch.zeros_like(bcx) if needs_bcx_grad else None
        dweight = torch.zeros((D, SHORT_CONV_KERNEL_SIZE), dtype=weight_dtype, device=weight.device) if needs_weight_grad else None
        return dbcx, dweight

    left_halo, left_seq_idx = _validate_halo(
        "left_halo", left_halo, left_seq_idx, B=B, D=D, has_seq_idx=has_seq_idx, device=bcx.device
    )
    right_dh, right_seq_idx = _validate_halo(
        "right_dh", right_dh, right_seq_idx, B=B, D=D, has_seq_idx=has_seq_idx, device=bcx.device
    )

    dy = dy.contiguous()
    dbcx = torch.empty_like(bcx)
    num_t_tiles = triton.cdiv(T, _BLOCK_T)
    # Per-tile partial sums avoid FP32 atomic contention and keep backward bitwise deterministic.
    dw_partials = torch.empty((B * num_t_tiles, D, SHORT_CONV_KERNEL_SIZE), dtype=torch.float32, device=bcx.device)
    has_left_halo = left_halo is not None
    has_right_halo = right_dh is not None
    grid = (triton.cdiv(D, _BLOCK_D), num_t_tiles, B)
    _short_conv_bwd_kernel[grid](
        bcx,
        weight,
        seq_idx if has_seq_idx else bcx,
        dy,
        left_halo if has_left_halo else bcx,
        left_seq_idx if (has_left_halo and has_seq_idx) else bcx,
        right_dh if has_right_halo else bcx,
        right_seq_idx if (has_right_halo and has_seq_idx) else bcx,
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
        left_halo.stride(0) if has_left_halo else 0,
        left_halo.stride(1) if has_left_halo else 0,
        left_seq_idx.stride(0) if (has_left_halo and has_seq_idx) else 0,
        right_dh.stride(0) if has_right_halo else 0,
        right_dh.stride(1) if has_right_halo else 0,
        right_seq_idx.stride(0) if (has_right_halo and has_seq_idx) else 0,
        HAS_SEQ_IDX=has_seq_idx,
        HAS_LEFT_HALO=has_left_halo,
        HAS_RIGHT_HALO=has_right_halo,
        BLOCK_T=_BLOCK_T,
        BLOCK_D=_BLOCK_D,
    )

    dbcx_out = dbcx if needs_bcx_grad else None
    dweight = dw_partials.sum(dim=0).to(weight_dtype) if needs_weight_grad else None
    return dbcx_out, dweight


class _FusedShortConv(torch.autograd.Function):
    @staticmethod
    def forward(ctx, bcx: torch.Tensor, weight: torch.Tensor, seq_idx: torch.Tensor | None) -> torch.Tensor:
        y, bcx_contig, weight_cast, seq_idx_i32 = launch_short_conv_fwd(bcx, weight, seq_idx)
        # Save only (bcx, weight, seq_idx); B*x and conv_out are recomputed in backward.
        ctx.save_for_backward(bcx_contig, weight_cast, seq_idx_i32)
        ctx.weight_dtype = weight.dtype
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, dy: torch.Tensor):
        bcx, weight, seq_idx = ctx.saved_tensors
        dbcx_out, dweight = launch_short_conv_bwd(
            bcx,
            weight,
            dy,
            seq_idx,
            weight_dtype=ctx.weight_dtype,
            needs_bcx_grad=ctx.needs_input_grad[0],
            needs_weight_grad=ctx.needs_input_grad[1],
        )
        return dbcx_out, dweight, None


def fused_short_conv(bcx: torch.Tensor, weight: torch.Tensor, seq_idx: torch.Tensor | None = None) -> torch.Tensor:
    """Compute ``C * causal_conv1d(B * x, weight, seq_idx)`` directly from token-major ``[B, T, 3 * D]`` ``bcx``."""
    return _FusedShortConv.apply(bcx, weight, seq_idx)


def warm_fused_short_conv(dtype: torch.dtype, device: torch.device, *, include_halos: bool = False) -> None:
    """Compile forward and backward Triton variants (with and without ``seq_idx``, and optional CP boundary halos)."""
    if device.type != "cuda" or dtype not in _SUPPORTED_DTYPES:
        return
    with torch.inference_mode(False), torch.enable_grad():
        for use_seq_idx in (False, True):
            bcx = torch.zeros((1, 4, 3 * 16), dtype=dtype, device=device, requires_grad=True)
            weight = torch.zeros((16, SHORT_CONV_KERNEL_SIZE), dtype=dtype, device=device, requires_grad=True)
            seq_idx = torch.zeros((1, 4), dtype=torch.int32, device=device) if use_seq_idx else None
            out = fused_short_conv(bcx, weight, seq_idx=seq_idx)
            torch.autograd.grad(out, (bcx, weight), torch.ones_like(out))
            if include_halos:
                halo = torch.zeros((1, SHORT_CONV_KERNEL_SIZE - 1, 16), dtype=torch.float32, device=device)
                halo_seq = torch.zeros((1, SHORT_CONV_KERNEL_SIZE - 1), dtype=torch.int32, device=device) if use_seq_idx else None
                dy = torch.ones((1, 4, 16), dtype=dtype, device=device)
                for left in (False, True):
                    if left:
                        launch_short_conv_fwd(
                            bcx.detach(),
                            weight.detach(),
                            seq_idx,
                            left_halo=halo,
                            left_seq_idx=halo_seq,
                        )
                    for right in (False, True):
                        if not left and not right:
                            continue
                        launch_short_conv_bwd(
                            bcx.detach(),
                            weight.detach(),
                            dy,
                            seq_idx,
                            weight_dtype=dtype,
                            left_halo=halo if left else None,
                            left_seq_idx=halo_seq if left else None,
                            right_dh=halo if right else None,
                            right_seq_idx=halo_seq if right else None,
                        )
