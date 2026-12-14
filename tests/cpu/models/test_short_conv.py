#!/usr/bin/env python
"""LFM2 ShortConv patcher and config flag tests: selective patching, idempotency, fallback guards, fused dispatch
and LoRA gradient flow, default-off config parsing, and no-op behavior on non-LFM2 models."""

import copy
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from peft import LoraConfig, get_peft_model
from transformers.models.lfm2 import Lfm2Config, Lfm2ForCausalLM
from transformers.models.lfm2_moe import Lfm2MoeConfig, Lfm2MoeForCausalLM
from transformers.models.lfm2_moe.modeling_lfm2_moe import Lfm2MoeShortConv
from transformers.models.qwen3 import Qwen3Config, Qwen3ForCausalLM

from halo.configs.parser import HaloArgumentParser
from halo.configs.script_arguments import ModelLoadArguments
from halo.configs.sft import SFTScriptArguments
from halo.entrypoints import model_setup
from halo.models.families import lfm2 as lfm2_family
from halo.models.families.lfm2 import apply_fused_short_conv


def _tiny_lfm2_moe(*, L_cache: int = 3, conv_bias: bool = False) -> Lfm2MoeForCausalLM:
    torch.manual_seed(0)
    config = Lfm2MoeConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=32,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_dense_layers=1,
        num_experts=4,
        num_experts_per_tok=2,
        max_position_embeddings=128,
        layer_types=["conv", "full_attention", "conv"],
        conv_L_cache=L_cache,
        conv_bias=conv_bias,
    )
    return Lfm2MoeForCausalLM(config)


def _tiny_lfm2_dense() -> Lfm2ForCausalLM:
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
    )
    return Lfm2ForCausalLM(config)


def _tiny_qwen3() -> Qwen3ForCausalLM:
    torch.manual_seed(0)
    return Qwen3ForCausalLM(
        Qwen3Config(
            vocab_size=128,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
        )
    )


def _cpu_ref_short_conv(bcx: torch.Tensor, weight: torch.Tensor, seq_idx: torch.Tensor | None = None) -> torch.Tensor:
    B, T, width = bcx.shape
    D = width // 3
    b_t, c_t, x_t = bcx.split(D, dim=-1)
    u = b_t * x_t
    u_m1 = torch.cat([torch.zeros((B, 1, D), dtype=u.dtype, device=u.device), u[:, :-1]], dim=1)
    pad2 = min(2, T)
    u_m2 = torch.cat([torch.zeros((B, pad2, D), dtype=u.dtype, device=u.device), u[:, : T - pad2]], dim=1)
    if seq_idx is not None:
        s = seq_idx.to(torch.int64)
        s_m1 = torch.cat([torch.full((B, 1), -1, dtype=torch.int64, device=u.device), s[:, :-1]], dim=1)
        s_m2 = torch.cat([torch.full((B, pad2), -1, dtype=torch.int64, device=u.device), s[:, : T - pad2]], dim=1)
        u_m1 = torch.where((s_m1 == s).unsqueeze(-1), u_m1, 0.0)
        u_m2 = torch.where((s_m2 == s).unsqueeze(-1), u_m2, 0.0)
    h = weight[:, 2] * u + weight[:, 1] * u_m1 + weight[:, 0] * u_m2
    return c_t * h


def test_patches_only_short_conv_modules_on_lfm2_moe_and_dense():
    moe = _tiny_lfm2_moe()
    layer0_conv = moe.model.layers[0].conv
    layer1_attn = moe.model.layers[1].self_attn
    layer2_conv = moe.model.layers[2].conv
    orig_in_proj = layer0_conv.in_proj.forward
    orig_out_proj = layer0_conv.out_proj.forward
    orig_attn = layer1_attn.forward
    orig_ffn = moe.model.layers[2].feed_forward.forward

    assert apply_fused_short_conv(moe) == 2
    assert getattr(layer0_conv.forward, "_halo_fused_short_conv", False)
    assert getattr(layer2_conv.forward, "_halo_fused_short_conv", False)
    assert "forward" not in layer0_conv.in_proj.__dict__ and layer0_conv.in_proj.forward == orig_in_proj
    assert "forward" not in layer0_conv.out_proj.__dict__ and layer0_conv.out_proj.forward == orig_out_proj
    assert "forward" not in layer1_attn.__dict__ and layer1_attn.forward == orig_attn
    assert "forward" not in moe.model.layers[2].feed_forward.__dict__
    assert moe.model.layers[2].feed_forward.forward == orig_ffn

    dense = _tiny_lfm2_dense()
    assert apply_fused_short_conv(dense) == 1
    assert getattr(dense.model.layers[0].conv.forward, "_halo_fused_short_conv", False)


def test_apply_fused_short_conv_is_idempotent():
    model = _tiny_lfm2_moe()
    assert apply_fused_short_conv(model) == 2
    first_fwd = model.model.layers[0].conv.forward
    assert apply_fused_short_conv(model) == 0
    assert model.model.layers[0].conv.forward is first_fwd


def test_noop_on_non_lfm2_model():
    assert apply_fused_short_conv(SimpleNamespace()) == 0
    qwen = _tiny_qwen3()
    before = {name: mod.forward for name, mod in qwen.named_modules()}
    assert apply_fused_short_conv(qwen) == 0
    assert {name: mod.forward for name, mod in qwen.named_modules()} == before


def test_fallbacks_invoke_original_forward_and_skip_fused_kernel(monkeypatch):
    def _must_not_run(*args, **kwargs):
        raise AssertionError("fused_short_conv must not run on fallback path")

    monkeypatch.setattr(lfm2_family, "fused_short_conv", _must_not_run)

    # 1. CPU tensors fallback matches unpatched forward exactly.
    ref_conv = _tiny_lfm2_moe().model.layers[0].conv
    patched_conv = copy.deepcopy(ref_conv)
    assert apply_fused_short_conv(patched_conv) == 1
    x = torch.randn(2, 8, 32)
    with torch.no_grad():
        assert torch.equal(patched_conv(x), ref_conv(x))

    # 2. attention_mask != None fallback matches unpatched forward.
    mask = torch.ones(2, 8, dtype=torch.long)
    mask[:, -2:] = 0
    with torch.no_grad():
        assert torch.equal(patched_conv(x, attention_mask=mask), ref_conv(x, attention_mask=mask))

    # 3. conv.bias != None fallback matches unpatched forward.
    biased_ref = _tiny_lfm2_moe(conv_bias=True).model.layers[0].conv
    biased_patched = copy.deepcopy(biased_ref)
    assert apply_fused_short_conv(biased_patched) == 1
    with torch.no_grad():
        assert torch.equal(biased_patched(x), biased_ref(x))

    # 4. L_cache != 3 fallback matches unpatched forward.
    k5_ref = _tiny_lfm2_moe(L_cache=5).model.layers[0].conv
    k5_patched = copy.deepcopy(k5_ref)
    assert apply_fused_short_conv(k5_patched) == 1
    with torch.no_grad():
        assert torch.equal(k5_patched(x), k5_ref(x))

    # 5. All predicate guard cases verified directly when CUDA check is satisfied.
    class _FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self) -> bool:
            return True

    class _FakeCudaParam(torch.nn.Parameter):
        @property
        def is_cuda(self) -> bool:
            return True

    fake_x = x.as_subclass(_FakeCudaTensor)
    fake_conv = copy.deepcopy(ref_conv)
    fake_conv.conv.weight = _FakeCudaParam(fake_conv.conv.weight.detach(), requires_grad=False)

    assert lfm2_family._can_run_fused(fake_conv, fake_x, None, None, {})
    assert not lfm2_family._can_run_fused(fake_conv, fake_x, object(), None, {})
    assert not lfm2_family._can_run_fused(fake_conv, fake_x, None, None, {"cache_params": object()})
    assert not lfm2_family._can_run_fused(fake_conv, fake_x, None, None, {"past_key_values": object()})
    assert not lfm2_family._can_run_fused(fake_conv, fake_x, None, mask, {})
    assert not lfm2_family._can_run_fused(fake_conv, fake_x.double(), None, None, {})
    assert not lfm2_family._can_run_fused(biased_patched, fake_x, None, None, {})
    assert not lfm2_family._can_run_fused(k5_patched, fake_x, None, None, {})
    bad_seq_shape = torch.zeros((2, 7), dtype=torch.int32).as_subclass(_FakeCudaTensor)
    bad_seq_dtype = torch.zeros((2, 8), dtype=torch.float32).as_subclass(_FakeCudaTensor)
    bad_seq_bool = torch.zeros((2, 8), dtype=torch.bool).as_subclass(_FakeCudaTensor)
    assert not lfm2_family._can_run_fused(fake_conv, fake_x, None, None, {"seq_idx": bad_seq_shape})
    assert not lfm2_family._can_run_fused(fake_conv, fake_x, None, None, {"seq_idx": bad_seq_dtype})
    assert not lfm2_family._can_run_fused(fake_conv, fake_x, None, None, {"seq_idx": bad_seq_bool})
    good_seq = torch.zeros((2, 8), dtype=torch.int32).as_subclass(_FakeCudaTensor)
    assert lfm2_family._can_run_fused(fake_conv, fake_x, None, None, {"seq_idx": good_seq})


def test_fused_dispatch_calls_in_proj_fused_kernel_and_out_proj(monkeypatch):
    ref_conv: Lfm2MoeShortConv = _tiny_lfm2_moe().model.layers[0].conv
    patched_conv = copy.deepcopy(ref_conv)
    assert apply_fused_short_conv(patched_conv) == 1

    calls: list[torch.Tensor | None] = []

    def _stub_fused(bcx: torch.Tensor, weight: torch.Tensor, seq_idx: torch.Tensor | None = None) -> torch.Tensor:
        calls.append(seq_idx)
        return _cpu_ref_short_conv(bcx, weight, seq_idx=seq_idx)

    monkeypatch.setattr(lfm2_family, "_can_run_fused", lambda *args: True)
    monkeypatch.setattr(lfm2_family, "fused_short_conv", _stub_fused)

    x_ref = torch.randn(2, 10, 32, requires_grad=True)
    x_pat = x_ref.detach().clone().requires_grad_(True)
    seq_idx = torch.tensor([[0, 0, 0, 1, 1, 1, 1, 2, 2, 2], [0, 0, 1, 1, 1, 2, 2, 2, 2, 2]], dtype=torch.int32)

    y_ref = ref_conv(x_ref, seq_idx=seq_idx)
    y_pat = patched_conv(x_pat, seq_idx=seq_idx)
    assert len(calls) == 1 and calls[0] is seq_idx
    assert torch.allclose(y_pat, y_ref, atol=1e-5, rtol=1e-5)

    dy = torch.randn_like(y_ref)
    y_ref.backward(dy)
    y_pat.backward(dy)
    assert torch.allclose(x_pat.grad, x_ref.grad, atol=1e-5, rtol=1e-5)
    for (name, p_pat), (_, p_ref) in zip(patched_conv.named_parameters(), ref_conv.named_parameters(), strict=True):
        assert torch.allclose(p_pat.grad, p_ref.grad, atol=1e-5, rtol=1e-5), name


@pytest.mark.parametrize("patch_before_peft", [False, True])
def test_lora_gradient_flow_through_in_proj_and_out_proj(monkeypatch, patch_before_peft):
    base = _tiny_lfm2_moe()
    if patch_before_peft:
        assert apply_fused_short_conv(base) == 2
    peft_model = get_peft_model(base, LoraConfig(r=4, lora_alpha=8, target_modules=["in_proj", "out_proj"]))
    if not patch_before_peft:
        assert apply_fused_short_conv(peft_model) == 2

    monkeypatch.setattr(lfm2_family, "_can_run_fused", lambda *args: True)
    monkeypatch.setattr(lfm2_family, "fused_short_conv", _cpu_ref_short_conv)

    input_ids = torch.randint(0, 128, (2, 10))
    seq_idx = torch.tensor([[0, 0, 0, 1, 1, 1, 1, 2, 2, 2], [0, 0, 1, 1, 1, 2, 2, 2, 2, 2]], dtype=torch.int32)
    out = peft_model(input_ids=input_ids, seq_idx=seq_idx, use_cache=False)
    out.logits.square().mean().backward()

    lora_grads = {name: p.grad for name, p in peft_model.named_parameters() if "lora_" in name and p.requires_grad}
    assert any("in_proj" in name and g is not None and g.abs().sum() > 0 for name, g in lora_grads.items())
    assert any("out_proj" in name and g is not None and g.abs().sum() > 0 for name, g in lora_grads.items())
    for name, p in peft_model.named_parameters():
        if ".conv.conv." in name:
            assert p.grad is None


def test_use_fused_short_conv_defaults_on_in_config_and_parser(tmp_path):
    assert ModelLoadArguments().use_fused_short_conv is True
    assert SFTScriptArguments().use_fused_short_conv is True

    parser = HaloArgumentParser((SFTScriptArguments,))
    cfg_default = tmp_path / "default.yaml"
    cfg_default.write_text("dataset: test\n", encoding="utf-8")
    (args_default,) = parser.parse_dict(parser.load_values([str(cfg_default)]))
    assert args_default.use_fused_short_conv is True

    (args_cli,) = parser.parse_dict(parser.load_values([str(cfg_default), "--use_fused_short_conv=false"]))
    assert args_cli.use_fused_short_conv is False

    cfg_opt_out = tmp_path / "opt_out.yaml"
    cfg_opt_out.write_text("dataset: test\nuse_fused_short_conv: false\n", encoding="utf-8")
    (args_opt_out,) = parser.parse_dict(parser.load_values([str(cfg_opt_out)]))
    assert args_opt_out.use_fused_short_conv is False


def test_load_model_and_tokenizer_wires_use_fused_short_conv(monkeypatch):
    context = SimpleNamespace(
        model_source="tiny",
        parallelism_config=object(),
        resume_checkpoint=None,
        policy_from_checkpoint=False,
    )
    training_config = SimpleNamespace(use_liger_kernel=False, liger_kernel_config=None, seed=42)
    model_config = SimpleNamespace(
        model_name_or_path="tiny",
        trust_remote_code=False,
        attn_implementation=None,
        model_revision=None,
        tokenizer_subfolder=None,
    )

    monkeypatch.setattr(model_setup, "resolve_training_dtype", lambda _cfg: torch.float32)
    monkeypatch.setattr(model_setup, "resolve_quantization_config", lambda _mc, _tc: None)
    monkeypatch.setattr(model_setup, "finalize_liger_after_direct_load", lambda *_args: None)

    for use_fused in (False, True, None):
        model = _tiny_lfm2_moe()
        monkeypatch.setattr(model_setup, "load_distributed_model", lambda *_a, m=model, **_kw: (m, MagicMock()))
        args = SimpleNamespace(reset_sinks=True, train_sinks=False, text_only_model=False)
        if use_fused is not None:
            args.use_fused_short_conv = use_fused
        expected = True if use_fused is None else use_fused
        loaded, _ = model_setup.load_model_and_tokenizer(context, training_config, model_config, args)
        flags = [
            getattr(mod.forward, "_halo_fused_short_conv", False)
            for mod in loaded.modules()
            if isinstance(mod, Lfm2MoeShortConv)
        ]
        assert flags == [expected, expected]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
