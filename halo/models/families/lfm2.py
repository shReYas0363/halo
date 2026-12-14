"""Fused token-major ShortConv forward patching for LFM2 / LFM2.5 models."""

from __future__ import annotations

import functools
import logging

import torch
import torch.nn as nn
from transformers.models.lfm2.modeling_lfm2 import Lfm2ShortConv
from transformers.models.lfm2_moe.modeling_lfm2_moe import Lfm2MoeShortConv

from halo.kernels.short_conv import SHORT_CONV_KERNEL_SIZE, fused_short_conv, warm_fused_short_conv
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

SHORT_CONV_CLASSES = (Lfm2MoeShortConv, Lfm2ShortConv)
_SHORT_CONV_CLASSES = SHORT_CONV_CLASSES
_SUPPORTED_DTYPES = (torch.float32, torch.bfloat16, torch.float16)
SHORT_CONV_PATCHED_ATTR = "_halo_fused_short_conv"
_PATCHED_ATTR = SHORT_CONV_PATCHED_ATTR


def _can_run_fused(module: nn.Module, hidden_states: torch.Tensor, cache, attention_mask, kwargs: dict) -> bool:
    if cache is not None or kwargs.get("cache_params") is not None or kwargs.get("past_key_values") is not None:
        return False
    if attention_mask is not None:
        return False
    conv = getattr(module, "conv", None)
    if conv is None or conv.bias is not None:
        return False
    if getattr(module, "conv_kernel_size", None) != SHORT_CONV_KERNEL_SIZE:
        return False
    if conv.kernel_size != (SHORT_CONV_KERNEL_SIZE,):
        return False
    weight = conv.weight
    if weight.ndim != 3 or weight.shape != (conv.in_channels, 1, SHORT_CONV_KERNEL_SIZE):
        return False
    if not hidden_states.is_cuda or not weight.is_cuda:
        return False
    if hidden_states.dtype not in _SUPPORTED_DTYPES:
        return False
    seq_idx = kwargs.get("seq_idx")
    return seq_idx is None or (
        isinstance(seq_idx, torch.Tensor)
        and seq_idx.is_cuda
        and seq_idx.shape == hidden_states.shape[:2]
        and not seq_idx.dtype.is_floating_point
        and seq_idx.dtype != torch.bool
    )


def _make_fused_forward(module: nn.Module, orig_forward):
    @functools.wraps(orig_forward)
    def forward(hidden_states: torch.Tensor, cache=None, attention_mask=None, **kwargs):
        if not _can_run_fused(module, hidden_states, cache, attention_mask, kwargs):
            return orig_forward(hidden_states, cache=cache, attention_mask=attention_mask, **kwargs)
        bcx = module.in_proj(hidden_states)
        y = fused_short_conv(bcx, module.conv.weight.squeeze(1), seq_idx=kwargs.get("seq_idx"))
        return module.out_proj(y)

    setattr(forward, _PATCHED_ATTR, True)
    return forward


def apply_fused_short_conv(model: nn.Module) -> int:
    """Patch ``Lfm2MoeShortConv`` and ``Lfm2ShortConv`` modules in place to run the fused Triton kernel."""
    if not isinstance(model, nn.Module):
        return 0
    patched = 0
    warm_targets: set[tuple[torch.dtype, torch.device]] = set()
    for module in model.modules():
        if not isinstance(module, _SHORT_CONV_CLASSES) or getattr(module.forward, _PATCHED_ATTR, False):
            continue
        module.forward = _make_fused_forward(module, module.forward)
        patched += 1
        weight = module.conv.weight
        if weight.is_cuda and not weight.is_meta and weight.dtype in _SUPPORTED_DTYPES:
            warm_targets.add((weight.dtype, weight.device))
    for dtype, device in warm_targets:
        warm_fused_short_conv(dtype, device)
    if patched and is_global_main_process():
        logger.info(f"Patched {patched} LFM2 ShortConv module(s) onto the fused Triton kernel")
    return patched
