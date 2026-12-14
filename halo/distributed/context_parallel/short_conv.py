"""Context-parallel 3-tap causal ShortConv via 2-token point-to-point boundary halo exchange."""

from __future__ import annotations

import functools
import logging

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.autograd.function import once_differentiable

from halo.distributed.context_parallel.config import CPConfigError
from halo.kernels.short_conv import (
    SHORT_CONV_KERNEL_SIZE,
    launch_short_conv_bwd,
    launch_short_conv_fwd,
    warm_fused_short_conv,
)
from halo.models.families.lfm2 import SHORT_CONV_CLASSES, SHORT_CONV_PATCHED_ATTR
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

_HALO_TOKENS = SHORT_CONV_KERNEL_SIZE - 1
CP_SHORT_CONV_PATCHED_ATTR = "_halo_cp_short_conv"


def _exchange_halo(
    send_data: torch.Tensor,
    send_seq: torch.Tensor | None,
    cp_group: dist.ProcessGroup,
    *,
    send_to: int | None,
    recv_from: int | None,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Point-to-point exchange of a 2-token boundary tensor (and optional ``seq_idx``) with neighbor ranks."""
    ops: list[dist.P2POp] = []
    if send_to is not None:
        peer_send = dist.get_global_rank(cp_group, send_to)
        ops.append(dist.P2POp(dist.isend, send_data, peer_send, group=cp_group))
        if send_seq is not None:
            ops.append(dist.P2POp(dist.isend, send_seq, peer_send, group=cp_group))

    recv_data: torch.Tensor | None = None
    recv_seq: torch.Tensor | None = None
    if recv_from is not None:
        peer_recv = dist.get_global_rank(cp_group, recv_from)
        recv_data = torch.empty_like(send_data)
        ops.append(dist.P2POp(dist.irecv, recv_data, peer_recv, group=cp_group))
        if send_seq is not None:
            recv_seq = torch.empty_like(send_seq)
            ops.append(dist.P2POp(dist.irecv, recv_seq, peer_recv, group=cp_group))

    if ops:
        for req in dist.batch_isend_irecv(ops):
            req.wait()
    return recv_data, recv_seq


def _cpu_short_conv_fwd(
    bcx: torch.Tensor,
    weight: torch.Tensor,
    seq_idx: torch.Tensor | None,
    left_halo: torch.Tensor | None,
    left_seq_idx: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    bcx = bcx.contiguous()
    weight_cast = weight.to(bcx.dtype).contiguous()
    seq_idx_i32 = seq_idx.to(torch.int32).contiguous() if seq_idx is not None else None
    B, T, width = bcx.shape
    D = width // 3
    if B == 0 or T == 0 or D == 0:
        return torch.empty((B, T, D), dtype=bcx.dtype, device=bcx.device), bcx, weight_cast, seq_idx_i32

    b_t, c_t, x_t = bcx.float().split(D, dim=-1)
    u = b_t * x_t
    w = weight_cast.float()
    if left_halo is not None:
        u_padded = torch.cat([left_halo.float(), u], dim=1)
        u_m1 = u_padded[:, 1:-1]
        u_m2 = u_padded[:, :-2]
        if seq_idx_i32 is not None:
            s_padded = torch.cat([left_seq_idx.to(torch.int32), seq_idx_i32], dim=1)
            s_m1 = s_padded[:, 1:-1]
            s_m2 = s_padded[:, :-2]
            u_m1 = torch.where((s_m1 == seq_idx_i32).unsqueeze(-1), u_m1, 0.0)
            u_m2 = torch.where((s_m2 == seq_idx_i32).unsqueeze(-1), u_m2, 0.0)
    else:
        u_m1 = torch.cat([torch.zeros((B, 1, D), dtype=torch.float32), u[:, :-1]], dim=1)
        pad2 = min(2, T)
        u_m2 = torch.cat([torch.zeros((B, pad2, D), dtype=torch.float32), u[:, : T - pad2]], dim=1)
        if seq_idx_i32 is not None:
            s_m1 = torch.cat([torch.full((B, 1), -1, dtype=torch.int32), seq_idx_i32[:, :-1]], dim=1)
            s_m2 = torch.cat([torch.full((B, pad2), -1, dtype=torch.int32), seq_idx_i32[:, : T - pad2]], dim=1)
            u_m1 = torch.where((s_m1 == seq_idx_i32).unsqueeze(-1), u_m1, 0.0)
            u_m2 = torch.where((s_m2 == seq_idx_i32).unsqueeze(-1), u_m2, 0.0)
    h = w[:, 2] * u + w[:, 1] * u_m1 + w[:, 0] * u_m2
    return (c_t * h).to(bcx.dtype), bcx, weight_cast, seq_idx_i32


def _cpu_short_conv_bwd(
    bcx: torch.Tensor,
    weight: torch.Tensor,
    dy: torch.Tensor,
    seq_idx: torch.Tensor | None,
    *,
    weight_dtype: torch.dtype,
    needs_bcx_grad: bool,
    needs_weight_grad: bool,
    left_halo: torch.Tensor | None,
    left_seq_idx: torch.Tensor | None,
    right_dh: torch.Tensor | None,
    right_seq_idx: torch.Tensor | None,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    B, T, width = bcx.shape
    D = width // 3
    if B == 0 or T == 0 or D == 0:
        dbcx = torch.zeros_like(bcx) if needs_bcx_grad else None
        dweight = torch.zeros((D, SHORT_CONV_KERNEL_SIZE), dtype=weight_dtype, device=weight.device) if needs_weight_grad else None
        return dbcx, dweight

    b_t, c_t, x_t = bcx.float().split(D, dim=-1)
    u = b_t * x_t
    dy_f = dy.float()
    dh = dy_f * c_t
    w = weight.float()

    if left_halo is not None:
        u_padded = torch.cat([left_halo.float(), u], dim=1)
        u_m1 = u_padded[:, 1:-1]
        u_m2 = u_padded[:, :-2]
        if seq_idx is not None:
            s_padded = torch.cat([left_seq_idx.to(torch.int32), seq_idx], dim=1)
            u_m1 = torch.where((s_padded[:, 1:-1] == seq_idx).unsqueeze(-1), u_m1, 0.0)
            u_m2 = torch.where((s_padded[:, :-2] == seq_idx).unsqueeze(-1), u_m2, 0.0)
    else:
        u_m1 = torch.cat([torch.zeros((B, 1, D), dtype=torch.float32), u[:, :-1]], dim=1)
        pad2 = min(2, T)
        u_m2 = torch.cat([torch.zeros((B, pad2, D), dtype=torch.float32), u[:, : T - pad2]], dim=1)
        if seq_idx is not None:
            s_m1 = torch.cat([torch.full((B, 1), -1, dtype=torch.int32), seq_idx[:, :-1]], dim=1)
            s_m2 = torch.cat([torch.full((B, pad2), -1, dtype=torch.int32), seq_idx[:, : T - pad2]], dim=1)
            u_m1 = torch.where((s_m1 == seq_idx).unsqueeze(-1), u_m1, 0.0)
            u_m2 = torch.where((s_m2 == seq_idx).unsqueeze(-1), u_m2, 0.0)

    h = w[:, 2] * u + w[:, 1] * u_m1 + w[:, 0] * u_m2

    dweight = None
    if needs_weight_grad:
        dw0 = (dh * u_m2).sum(dim=(0, 1))
        dw1 = (dh * u_m1).sum(dim=(0, 1))
        dw2 = (dh * u).sum(dim=(0, 1))
        dweight = torch.stack([dw0, dw1, dw2], dim=-1).to(weight_dtype)

    dbcx = None
    if needs_bcx_grad:
        if right_dh is not None:
            dh_padded = torch.cat([dh, right_dh.float()], dim=1)
            dh_p1 = dh_padded[:, 1 : T + 1]
            dh_p2 = dh_padded[:, 2 : T + 2]
            if seq_idx is not None:
                sr_padded = torch.cat([seq_idx, right_seq_idx.to(torch.int32)], dim=1)
                dh_p1 = torch.where((sr_padded[:, 1 : T + 1] == seq_idx).unsqueeze(-1), dh_p1, 0.0)
                dh_p2 = torch.where((sr_padded[:, 2 : T + 2] == seq_idx).unsqueeze(-1), dh_p2, 0.0)
        else:
            dh_p1 = torch.cat([dh[:, 1:], torch.zeros((B, 1, D), dtype=torch.float32)], dim=1)
            pad2 = min(2, T)
            dh_p2 = torch.cat([dh[:, pad2:], torch.zeros((B, pad2, D), dtype=torch.float32)], dim=1)
            if seq_idx is not None:
                s_p1 = torch.cat([seq_idx[:, 1:], torch.full((B, 1), -1, dtype=torch.int32)], dim=1)
                s_p2 = torch.cat([seq_idx[:, pad2:], torch.full((B, pad2), -1, dtype=torch.int32)], dim=1)
                dh_p1 = torch.where((s_p1 == seq_idx).unsqueeze(-1), dh_p1, 0.0)
                dh_p2 = torch.where((s_p2 == seq_idx).unsqueeze(-1), dh_p2, 0.0)
        du = w[:, 2] * dh + w[:, 1] * dh_p1 + w[:, 0] * dh_p2
        dbcx = torch.cat([du * x_t, dy_f * h, du * b_t], dim=-1).to(bcx.dtype)
    return dbcx, dweight


class _CPShortConvFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        bcx: torch.Tensor,
        weight: torch.Tensor,
        seq_idx: torch.Tensor | None,
        cp_group: dist.ProcessGroup | None,
        cp_size: int,
    ) -> torch.Tensor:
        if bcx.ndim != 3:
            raise ValueError(f"cp_short_conv expects 3D bcx [B, T, 3*D], got shape {tuple(bcx.shape)}")
        if weight.ndim != 2 or weight.shape[1] != SHORT_CONV_KERNEL_SIZE:
            raise ValueError(f"cp_short_conv expects weight [D, {SHORT_CONV_KERNEL_SIZE}], got shape {tuple(weight.shape)}")
        B, T, width = bcx.shape
        D = weight.shape[0]
        if width != 3 * D:
            raise ValueError(f"cp_short_conv expects bcx width {3 * D}, got {width}")
        if cp_size > 1 and T < _HALO_TOKENS:
            raise ValueError(
                f"CP ShortConv requires local chunk length >= {_HALO_TOKENS} for 2-token halo exchange, got T={T}"
            )

        left_halo: torch.Tensor | None = None
        left_seq_idx: torch.Tensor | None = None
        bcx_c = bcx.contiguous()
        seq_i32 = seq_idx.to(torch.int32).contiguous() if seq_idx is not None else None
        if seq_i32 is not None and seq_i32.shape != (B, T):
            raise ValueError(f"cp_short_conv expects seq_idx of shape {(B, T)}, got {tuple(seq_i32.shape)}")

        if cp_size > 1 and cp_group is not None and B > 0 and D > 0:
            cp_rank = dist.get_rank(cp_group)
            # Compute tail B*x in FP32 to match the single-GPU kernel's register precision across seams.
            tail_u = (bcx_c[:, -_HALO_TOKENS:, :D].float() * bcx_c[:, -_HALO_TOKENS:, 2 * D :].float()).contiguous()
            tail_seq = seq_i32[:, -_HALO_TOKENS:].contiguous() if seq_i32 is not None else None
            send_to = cp_rank + 1 if cp_rank + 1 < cp_size else None
            recv_from = cp_rank - 1 if cp_rank > 0 else None
            left_halo, left_seq_idx = _exchange_halo(tail_u, tail_seq, cp_group, send_to=send_to, recv_from=recv_from)

        if bcx_c.is_cuda:
            y, bcx_saved, weight_cast, seq_saved = launch_short_conv_fwd(
                bcx_c, weight, seq_i32, left_halo=left_halo, left_seq_idx=left_seq_idx
            )
        else:
            y, bcx_saved, weight_cast, seq_saved = _cpu_short_conv_fwd(
                bcx_c, weight, seq_i32, left_halo=left_halo, left_seq_idx=left_seq_idx
            )

        ctx.save_for_backward(bcx_saved, weight_cast, seq_saved, left_halo, left_seq_idx)
        ctx.weight_dtype = weight.dtype
        ctx.cp_group = cp_group
        ctx.cp_size = cp_size
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, dy: torch.Tensor):
        bcx, weight, seq_idx, left_halo, left_seq_idx = ctx.saved_tensors
        B, T, width = bcx.shape
        D = width // 3
        dy_c = dy.contiguous()

        right_dh: torch.Tensor | None = None
        right_seq_idx: torch.Tensor | None = None
        if ctx.cp_size > 1 and ctx.cp_group is not None and B > 0 and D > 0:
            cp_rank = dist.get_rank(ctx.cp_group)
            head_dh = (dy_c[:, :_HALO_TOKENS, :].float() * bcx[:, :_HALO_TOKENS, D : 2 * D].float()).contiguous()
            head_seq = seq_idx[:, :_HALO_TOKENS].contiguous() if seq_idx is not None else None
            send_to = cp_rank - 1 if cp_rank > 0 else None
            recv_from = cp_rank + 1 if cp_rank + 1 < ctx.cp_size else None
            right_dh, right_seq_idx = _exchange_halo(
                head_dh, head_seq, ctx.cp_group, send_to=send_to, recv_from=recv_from
            )

        if bcx.is_cuda:
            dbcx, dweight = launch_short_conv_bwd(
                bcx,
                weight,
                dy_c,
                seq_idx,
                weight_dtype=ctx.weight_dtype,
                needs_bcx_grad=ctx.needs_input_grad[0],
                needs_weight_grad=ctx.needs_input_grad[1],
                left_halo=left_halo,
                left_seq_idx=left_seq_idx,
                right_dh=right_dh,
                right_seq_idx=right_seq_idx,
            )
        else:
            dbcx, dweight = _cpu_short_conv_bwd(
                bcx,
                weight,
                dy_c,
                seq_idx,
                weight_dtype=ctx.weight_dtype,
                needs_bcx_grad=ctx.needs_input_grad[0],
                needs_weight_grad=ctx.needs_input_grad[1],
                left_halo=left_halo,
                left_seq_idx=left_seq_idx,
                right_dh=right_dh,
                right_seq_idx=right_seq_idx,
            )
        return dbcx, dweight, None, None, None


def cp_short_conv(
    bcx: torch.Tensor,
    weight: torch.Tensor,
    cp_group: dist.ProcessGroup | None,
    cp_size: int,
    seq_idx: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute 3-tap causal ShortConv across ``cp_group`` with a 2-token P2P halo exchange."""
    return _CPShortConvFunction.apply(bcx, weight, seq_idx, cp_group, cp_size)


def reject_unsupported_cp_short_conv(module: nn.Module) -> None:
    """Raise :class:`CPConfigError` if a ShortConv module uses an unsupported kernel size, bias, or weight shape."""
    conv = getattr(module, "conv", None)
    if conv is None:
        raise CPConfigError(f"LFM2 ShortConv module {type(module).__name__} has no .conv layer for CP.")
    kernel_size = getattr(module, "conv_kernel_size", None)
    if kernel_size != SHORT_CONV_KERNEL_SIZE or conv.kernel_size != (SHORT_CONV_KERNEL_SIZE,):
        raise CPConfigError(
            f"Ulysses CP for LFM2 ShortConv requires L_cache={SHORT_CONV_KERNEL_SIZE}, "
            f"got conv_kernel_size={kernel_size}, conv.kernel_size={conv.kernel_size}."
        )
    if conv.bias is not None:
        raise CPConfigError("Ulysses CP for LFM2 ShortConv does not support conv.bias != None.")
    weight = conv.weight
    if weight.ndim != 3 or weight.shape != (conv.in_channels, 1, SHORT_CONV_KERNEL_SIZE):
        raise CPConfigError(
            f"Ulysses CP for LFM2 ShortConv expects weight shape {(conv.in_channels, 1, SHORT_CONV_KERNEL_SIZE)}, "
            f"got {tuple(weight.shape)}."
        )


def _make_cp_forward(module: nn.Module, orig_forward, cp_group: dist.ProcessGroup | None, cp_size: int):
    @functools.wraps(orig_forward)
    def forward(hidden_states: torch.Tensor, cache=None, attention_mask=None, **kwargs):
        if cache is not None or kwargs.get("cache_params") is not None or kwargs.get("past_key_values") is not None:
            raise CPConfigError(
                "LFM2 ShortConv under Context Parallelism is training-only and does not support KV/conv caching."
            )
        if attention_mask is not None:
            raise CPConfigError(
                "LFM2 ShortConv under Context Parallelism expects attention_mask=None; packed docs use seq_idx."
            )
        reject_unsupported_cp_short_conv(module)
        bcx = module.in_proj(hidden_states)
        y = cp_short_conv(bcx, module.conv.weight.squeeze(1), cp_group, cp_size, seq_idx=kwargs.get("seq_idx"))
        return module.out_proj(y)

    setattr(forward, SHORT_CONV_PATCHED_ATTR, True)
    setattr(forward, CP_SHORT_CONV_PATCHED_ATTR, True)
    return forward


def apply_cp_short_conv(model: nn.Module, cp_group: dist.ProcessGroup | None, cp_size: int) -> int:
    """Patch ``Lfm2MoeShortConv`` and ``Lfm2ShortConv`` layers in place for 2-token halo-exchanged CP."""
    if not isinstance(model, nn.Module):
        return 0
    patched = 0
    warm_targets: set[tuple[torch.dtype, torch.device]] = set()
    for module in model.modules():
        if not isinstance(module, SHORT_CONV_CLASSES):
            continue
        if (
            getattr(module.forward, CP_SHORT_CONV_PATCHED_ATTR, False)
            and getattr(module, "_halo_cp_group", None) is cp_group
            and getattr(module, "_halo_cp_size", None) == cp_size
        ):
            continue
        reject_unsupported_cp_short_conv(module)
        base_forward = getattr(module.forward, "__wrapped__", module.forward)
        module.forward = _make_cp_forward(module, base_forward, cp_group, cp_size)
        module._halo_cp_group = cp_group
        module._halo_cp_size = cp_size
        patched += 1
        weight = module.conv.weight
        if weight.is_cuda and not weight.is_meta:
            warm_targets.add((weight.dtype, weight.device))
    for dtype, device in warm_targets:
        warm_fused_short_conv(dtype, device, include_halos=True)
    if patched and is_global_main_process():
        logger.info(f"Patched {patched} LFM2 ShortConv layer(s) for Ulysses CP (cp_size={cp_size})")
    return patched
