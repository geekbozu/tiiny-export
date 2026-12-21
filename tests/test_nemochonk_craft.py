"""Small real-weight Craft checks for NemoChonk."""

from __future__ import annotations

import json
import os
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest
import tiiny_ir as tir
import torch
from safetensors import safe_open
from torch.nn import functional

from tiiny_craft import CheckpointBinding
from tiiny_craft.ops.matmul import MatMul
from tiiny_craft.runtime import dispatch
from tiiny_craft.runtime.session import Session
from tiiny_craft.runtime.weights import WeightRef, WeightStore
from tiiny_export.exporters.common.craft.graph import ComponentGraph, GraphBuilder
from tiiny_export.exporters.llm.nemochonk.checkpoint import dequantize_mxfp4
from tiiny_export.exporters.llm.nemochonk.craft.graph import (
    build_dense_block_probe_graph,
    build_dsa_decode_graph,
    build_expert_graph,
    build_gdp_decode_graph,
    build_head_probe_graph,
    build_moe_probe_graph,
    build_mtp_probe_graph,
    build_vision_block_probe_graph,
    build_vision_patch_embed_graph,
    build_vision_post_graph,
)
from tiiny_export.exporters.llm.nemochonk.craft.model import GDPCachePorts, NemoChonkExpert
from tiiny_export.exporters.llm.nemochonk.craft.prefill import (
    NemoChonkDenseDSAAttentionPrefill,
    NemoChonkGDPAttentionPrefill,
    _ArrayConstant,
    register_prefill_constants,
)
from tiiny_export.exporters.llm.nemochonk.craft.verify import (
    NemoChonkDenseDSAAttentionVerify,
    NemoChonkGDPAttentionVerify,
)
from tiiny_export.exporters.llm.nemochonk.craft.weights import NemoChonkWeightResolver


def test_real_expert_craft_session_matches_source_math() -> None:
    model_dir = os.environ.get("NEMOCHONK_MODEL_DIR")
    if model_dir is None:
        pytest.skip("set NEMOCHONK_MODEL_DIR to run the real-checkpoint fixture")
    root = Path(model_dir)
    index = json.loads((root / "consolidated.safetensors.index.json").read_text())["weight_map"]
    weights = {}
    for projection in ("w1", "w2"):
        key = f"layers.5.experts.0.{projection}"
        with safe_open(root / index[f"{key}.weight"], framework="numpy") as shard:
            packed = shard.get_tensor(f"{key}.weight")
            scales = shard.get_tensor(f"{key}.weight_scale")
        weights[projection] = dequantize_mxfp4(packed, scales, out_dtype=np.float16)

    expert = NemoChonkExpert(5, 0)
    expert.set_checkpoint_bindings(
        {
            "w1.weight": CheckpointBinding("w1", absolute=True),
            "w2.weight": CheckpointBinding("w2", absolute=True),
        }
    )
    component = build_expert_graph(expert)
    session = Session(WeightStore(weights.__getitem__), dtype=torch.float16)
    generator = torch.Generator().manual_seed(7)
    hidden = torch.randn((1, 1, 768), generator=generator, dtype=torch.float16)
    torch.set_num_threads(4)

    actual = session.run(component.plan, hidden)

    w1 = torch.from_numpy(weights["w1"])
    w2 = torch.from_numpy(weights["w2"])
    projected = functional.linear(hidden, w1)
    clamped = (16 * torch.tanh(projected.float() / 16)).to(torch.float16)
    expected = functional.linear(torch.relu(clamped).square(), w2)
    torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)


def test_gdp_decode_craft_session_matches_source_math() -> None:
    model_dir = os.environ.get("NEMOCHONK_MODEL_DIR")
    if model_dir is None:
        pytest.skip("set NEMOCHONK_MODEL_DIR to run the real-checkpoint fixture")
    root = Path(model_dir)
    component = build_gdp_decode_graph()
    resolver = NemoChonkWeightResolver(root, component.registry)
    session = Session(WeightStore(resolver), dtype=torch.float16)
    generator = torch.Generator().manual_seed(11)
    hidden = torch.randn((1, 1, 3072), generator=generator, dtype=torch.float16)
    ports = GDPCachePorts(
        conv=torch.zeros((1, 16896, 4), dtype=torch.float16),
        state=torch.zeros((1, 24, 128, 64), dtype=torch.float16),
    )
    current = torch.ones((1,), dtype=torch.int32)
    torch.set_num_threads(4)

    actual = session.run(
        component.plan,
        hidden,
        stage_inputs={1: tir.StageInputs((ports,))},
        data_inputs=(current,),
    )

    prefix = "layers.0.attention"

    def weight(suffix: str) -> torch.Tensor:
        value = resolver.read_checkpoint(f"{prefix}.{suffix}")
        return torch.from_numpy(value.astype(np.float16))

    query = functional.linear(hidden, weight("wq.weight"))
    key = functional.linear(hidden, weight("wk.weight"))
    value = functional.linear(hidden, weight("wv.weight"))
    gate = functional.linear(hidden, weight("wo_gate.weight")).reshape(1, 1, 24, 64)
    decay = functional.linear(hidden, weight("w_decay.weight"))
    beta = functional.linear(hidden, weight("w_beta.weight")).reshape(1, 1, 24, 3)
    mixed = torch.cat((query, key, value), dim=2).transpose(1, 2)
    cache_input = torch.cat((ports.conv, mixed), dim=2)
    conv_weight = torch.cat(
        (weight("q_conv1d.weight"), weight("k_conv1d.weight"), weight("v_conv1d.weight")),
        dim=0,
    )
    convolved = sum(cache_input[:, :, 1 + index] * conv_weight[:, index] for index in range(4))
    convolved = functional.silu(convolved)

    query = convolved[:, :3072].reshape(1, 1, 24, 128).transpose(1, 2)
    key = convolved[:, 3072:12288].reshape(1, 1, 24, 3, 128)
    value = convolved[:, 12288:].reshape(1, 1, 24, 3, 64)
    query = (
        functional.normalize(query.float(), p=2, dim=-1, eps=5e-5) * (128**-0.5)
    ).to(torch.float16)
    key = functional.normalize(key.float(), p=2, dim=-1, eps=5e-5).to(torch.float16)
    log_decay = -weight("decay.A_log").float().exp() * functional.softplus(
        decay.float() + weight("decay.dt_bias").float()
    )
    log_decay = log_decay.reshape(1, 24, 1)
    state = ports.state.clone()
    for index in range(3):
        update_key = key[:, :, :, index].reshape(1, 24, 1, 128)
        update_value = value[:, :, :, index].reshape(1, 24, 1, 64)
        update_beta = beta[:, :, :, index].float().sigmoid().reshape(1, 24, 1, 1)
        step_decay = log_decay if index == 0 else torch.zeros_like(log_decay)
        next_state = state.float() * step_decay.exp()[..., None]
        residual = (update_value.float() - update_key.float() @ next_state) * update_beta
        state = (next_state + update_key.float().transpose(-1, -2) @ residual).to(torch.float16)

    core = (state * query.reshape(1, 24, 128, 1)).sum(dim=2, keepdim=True).transpose(1, 2)
    core = core * functional.silu(gate)
    variance = core.float().pow(2).mean(dim=-1, keepdim=True)
    core = (core.float() * torch.rsqrt(variance + 1e-5)).to(torch.float16) * weight("o_norm.weight").reshape(24, 64)
    expected = functional.linear(core.reshape(1, 1, 1536), weight("wo.weight"))

    actual_output, actual_conv, actual_state = actual
    assert actual_conv.shape == (1, 16896, 4)
    torch.testing.assert_close(actual_state, state, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(actual_output, expected, rtol=5e-2, atol=5e-2)


def test_dsa_decode_craft_session_matches_source_math() -> None:
    model_dir = os.environ.get("NEMOCHONK_MODEL_DIR")
    if model_dir is None:
        pytest.skip("set NEMOCHONK_MODEL_DIR to run the real-checkpoint fixture")
    root = Path(model_dir)
    context_length, valid_tokens, top_k = 1024, 800, 512
    component = build_dsa_decode_graph(context_length=context_length, top_k=top_k)
    resolver = NemoChonkWeightResolver(root, component.registry)
    session = Session(WeightStore(resolver), dtype=torch.float16)

    def weight(name: str) -> torch.Tensor:
        return torch.from_numpy(resolver.read_checkpoint(name).astype(np.float16))

    prefix = "layers.5.attention"
    generator = torch.Generator().manual_seed(19)
    hidden = torch.randn((1, 1, 3072), generator=generator, dtype=torch.float16)
    context_hidden = torch.randn((valid_tokens, 3072), generator=generator, dtype=torch.float16)

    indexer_keys = functional.layer_norm(
        functional.linear(context_hidden, weight(f"{prefix}.indexer.wk.weight")),
        (128,),
        weight(f"{prefix}.indexer.k_norm.weight"),
        weight(f"{prefix}.indexer.k_norm.bias"),
        eps=1e-6,
    )
    indexer_cache = torch.zeros((1, context_length, 128), dtype=torch.float16)
    indexer_cache[0, :valid_tokens] = indexer_keys
    key_cache = torch.zeros((1, context_length, 256), dtype=torch.float16)
    value_cache = torch.zeros_like(key_cache)
    key_cache[0, :valid_tokens] = functional.linear(context_hidden, weight(f"{prefix}.wk.weight"))
    value_cache[0, :valid_tokens] = functional.linear(context_hidden, weight(f"{prefix}.wv.weight"))
    score_mask = torch.full((1, 1, context_length), -65504.0, dtype=torch.float16)
    score_mask[:, :, :valid_tokens] = 0.0
    torch.set_num_threads(4)

    actual = session.run(
        component.plan,
        hidden,
        data_inputs=(key_cache, value_cache, indexer_cache, score_mask),
    )
    actual_output, actual_selected, actual_key, actual_value, actual_indexer_key = actual

    q_indexer = functional.linear(
        functional.layer_norm(
            hidden,
            (3072,),
            weight(f"{prefix}.indexer.q_input_norm.weight"),
            weight(f"{prefix}.indexer.q_input_norm.bias"),
            eps=1e-6,
        ),
        weight(f"{prefix}.indexer.wq_b.weight"),
    ).reshape(4, 128)
    indexer_weights = functional.linear(hidden, weight(f"{prefix}.indexer.weights_proj.weight")).reshape(4, 1)
    scores = torch.relu(q_indexer @ indexer_cache[0].transpose(0, 1)) * indexer_weights
    scores = scores.sum(dim=0).reshape(1, 1, context_length) * (1.0 / (128 * 4) ** 0.5)
    scores = scores + score_mask
    expected_selected = torch.topk(scores, k=top_k, dim=-1, largest=True, sorted=True).indices

    indices = actual_selected[0, 0].long()
    assert torch.equal(torch.sort(actual_selected[0, 0]).values, torch.sort(expected_selected[0, 0]).values)

    query = functional.linear(hidden, weight(f"{prefix}.wq.weight")).reshape(1, 1, 16, 256)
    query = query.transpose(1, 2)
    selected_key = key_cache[:, indices].reshape(1, 1, top_k, 256).repeat_interleave(16, dim=1)
    selected_value = value_cache[:, indices].reshape(1, 1, top_k, 256).repeat_interleave(16, dim=1)
    selected_mask = score_mask[0, 0, indices].reshape(1, 1, 1, top_k)
    attended = functional.scaled_dot_product_attention(
        query, selected_key, selected_value, attn_mask=selected_mask, scale=256**-0.5, is_causal=False
    )
    attended = attended.transpose(1, 2).reshape(1, 1, 4096)
    expected_output = functional.linear(attended, weight(f"{prefix}.wo.weight"))

    assert actual_selected.shape == (1, 1, top_k)
    torch.testing.assert_close(
        actual_key, functional.linear(hidden, weight(f"{prefix}.wk.weight")), rtol=2e-3, atol=2e-3
    )
    torch.testing.assert_close(
        actual_value, functional.linear(hidden, weight(f"{prefix}.wv.weight")), rtol=2e-3, atol=2e-3
    )
    expected_indexer_key = functional.layer_norm(
        functional.linear(hidden, weight(f"{prefix}.indexer.wk.weight")),
        (128,),
        weight(f"{prefix}.indexer.k_norm.weight"),
        weight(f"{prefix}.indexer.k_norm.bias"),
        eps=1e-6,
    )
    torch.testing.assert_close(actual_indexer_key, expected_indexer_key, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(actual_output, expected_output, rtol=5e-2, atol=5e-2)


def test_real_moe_probe_matches_source_math() -> None:
    model_dir = os.environ.get("NEMOCHONK_MODEL_DIR")
    if model_dir is None:
        pytest.skip("set NEMOCHONK_MODEL_DIR to run the real-checkpoint fixture")
    root = Path(model_dir)
    component = build_moe_probe_graph(layer_idx=5)
    resolver = NemoChonkWeightResolver(root, component.registry)
    session = Session(WeightStore(resolver), dtype=torch.float16)

    def weight(name: str) -> torch.Tensor:
        return torch.from_numpy(resolver.read_checkpoint(name).astype(np.float16))

    def rms_norm(value: torch.Tensor, scale: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
        variance = value.float().pow(2).mean(dim=-1, keepdim=True)
        return (value.float() * torch.rsqrt(variance + eps)).to(torch.float16) * scale

    def clamped_relu2(value: torch.Tensor) -> torch.Tensor:
        clamped = 16 * torch.tanh(value.float() / 16)
        activated = torch.relu(clamped)
        return (activated * activated).to(torch.float16)

    prefix = "layers.5"
    generator = torch.Generator().manual_seed(23)
    shortcut_residual = torch.randn((1, 1, 3072), generator=generator, dtype=torch.float16)
    ffn_normed = torch.randn((1, 1, 3072), generator=generator, dtype=torch.float16)
    torch.set_num_threads(4)

    actual_routed, actual_shared, actual_scores, actual_indices = session.run(
        component.plan,
        shortcut_residual,
        data_inputs=(ffn_normed,),
    )

    shortcut = rms_norm(shortcut_residual, weight(f"{prefix}.shortcut_moe_pre_norm.weight"))
    logits = functional.linear(shortcut, weight(f"{prefix}.gate.weight"))
    scores = torch.sigmoid(logits)
    keys = scores + weight(f"{prefix}.router_biases").reshape(1, 1, 512)
    expected_indices = torch.topk(keys, k=10, dim=-1, largest=True, sorted=True).indices

    weight_map = json.loads((root / "consolidated.safetensors.index.json").read_text())["weight_map"]
    expert_weights = {}
    for projection in ("w1", "w2"):
        key = f"{prefix}.experts.0.{projection}"
        with safe_open(root / weight_map[f"{key}.weight"], framework="numpy") as shard:
            packed = shard.get_tensor(f"{key}.weight")
            scales = shard.get_tensor(f"{key}.weight_scale")
        expert_weights[projection] = torch.from_numpy(dequantize_mxfp4(packed, scales, out_dtype=np.float16))
    latent = functional.linear(shortcut, weight(f"{prefix}.routed_expert_down_proj.weight"))
    expert_hidden = functional.linear(latent, expert_weights["w1"])
    expert_hidden = clamped_relu2(expert_hidden)
    expert_out = functional.linear(expert_hidden, expert_weights["w2"])
    routed = functional.linear(
        rms_norm(expert_out, weight(f"{prefix}.routed_expert_norm.weight")),
        weight(f"{prefix}.routed_expert_up_proj.weight"),
    )
    shared_hidden = clamped_relu2(functional.linear(ffn_normed, weight(f"{prefix}.shared_experts.w1.weight")))
    shared = functional.linear(shared_hidden, weight(f"{prefix}.shared_experts.w2.weight"))

    torch.testing.assert_close(actual_scores, scores, rtol=2e-3, atol=2e-3)
    assert torch.equal(torch.sort(actual_indices[0, 0]).values, torch.sort(expected_indices[0, 0]).values)
    torch.testing.assert_close(actual_shared, shared, rtol=5e-2, atol=5e-2)
    torch.testing.assert_close(actual_routed, routed, rtol=5e-2, atol=5e-2)


def test_vision_patch_embed_craft_session_matches_source_math() -> None:
    model_dir = os.environ.get("NEMOCHONK_MODEL_DIR")
    if model_dir is None:
        pytest.skip("set NEMOCHONK_MODEL_DIR to run the real-checkpoint fixture")
    root = Path(model_dir)
    patches = 512
    component = build_vision_patch_embed_graph(patches=patches)
    resolver = NemoChonkWeightResolver(root, component.registry)
    session = Session(WeightStore(resolver), dtype=torch.float16)

    def weight(name: str) -> torch.Tensor:
        return torch.from_numpy(resolver.read_checkpoint(name).astype(np.float16))

    generator = torch.Generator().manual_seed(29)
    raw_patches = torch.randn((1, patches, 588), generator=generator, dtype=torch.float16)
    padded = torch.nn.functional.pad(raw_patches, (0, 52))
    torch.set_num_threads(4)
    actual = session.run(component.plan, padded)
    projected = torch.nn.functional.linear(raw_patches, weight("vision_encoder.patch_conv.weight").reshape(2048, 588))
    variance = projected.float().pow(2).mean(dim=-1, keepdim=True)
    expected = (projected.float() * torch.rsqrt(variance + 1e-5)).to(torch.float16) * weight(
        "vision_encoder.ln_pre.weight"
    )
    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)


def _pixtral_rope_cos_sin(grid_h: int, grid_w: int) -> tuple[torch.Tensor, torch.Tensor]:
    head_dim = 128
    theta = 10000.0
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    rows = torch.arange(grid_h, dtype=torch.float32).repeat_interleave(grid_w)
    cols = torch.arange(grid_w, dtype=torch.float32).repeat(grid_h)
    phase = torch.cat((rows[:, None] * freqs[::2][None, :], cols[:, None] * freqs[1::2][None, :]), dim=-1)
    cos = torch.cos(phase).to(torch.float16)
    sin = torch.sin(phase).to(torch.float16)
    return cos, sin


def test_vision_block_craft_session_matches_source_math() -> None:
    model_dir = os.environ.get("NEMOCHONK_MODEL_DIR")
    if model_dir is None:
        pytest.skip("set NEMOCHONK_MODEL_DIR to run the real-checkpoint fixture")
    root = Path(model_dir)
    patches = 512
    component = build_vision_block_probe_graph(patches=patches)
    resolver = NemoChonkWeightResolver(root, component.registry)
    session = Session(WeightStore(resolver), dtype=torch.float16)

    def weight(name: str) -> torch.Tensor:
        return torch.from_numpy(resolver.read_checkpoint(name).astype(np.float16))

    def rms_norm(value: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        variance = value.float().pow(2).mean(dim=-1, keepdim=True)
        return (value.float() * torch.rsqrt(variance + 1e-5)).to(torch.float16) * scale

    def interleaved_rope(value: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        pairs = value.reshape(1, patches, 16, 64, 2)
        real, imag = pairs[..., 0], pairs[..., 1]
        cos_b = cos.reshape(1, patches, 1, 64)
        sin_b = sin.reshape(1, patches, 1, 64)
        out = torch.stack((real * cos_b - imag * sin_b, real * sin_b + imag * cos_b), dim=-1)
        return out.reshape(1, patches, 16, 128)

    prefix = "vision_encoder.transformer.layers.0"
    grid_h, grid_w = 16, 32
    cos, sin = _pixtral_rope_cos_sin(grid_h, grid_w)
    rope_cos = torch.cat((cos, cos), dim=-1).reshape(1, patches, 1, 128)
    rope_sin = torch.cat((sin, sin), dim=-1).reshape(1, patches, 1, 128)
    generator = torch.Generator().manual_seed(31)
    hidden = torch.randn((1, patches, 2048), generator=generator, dtype=torch.float16)
    torch.set_num_threads(4)
    actual = session.run(component.plan, hidden, data_inputs=(rope_cos, rope_sin))

    normed = rms_norm(hidden, weight(f"{prefix}.attention_norm.weight"))
    query = functional.linear(normed, weight(f"{prefix}.attention.wq.weight")).reshape(1, patches, 16, 128)
    key = functional.linear(normed, weight(f"{prefix}.attention.wk.weight")).reshape(1, patches, 16, 128)
    value = functional.linear(normed, weight(f"{prefix}.attention.wv.weight")).reshape(1, patches, 16, 128)
    query = interleaved_rope(query, cos, sin).transpose(1, 2)
    key = interleaved_rope(key, cos, sin).transpose(1, 2)
    value = value.transpose(1, 2)
    attended = functional.scaled_dot_product_attention(query, key, value, is_causal=False)
    attended = attended.transpose(1, 2).reshape(1, patches, 2048)
    attended = hidden + functional.linear(attended, weight(f"{prefix}.attention.wo.weight"))
    ffn_input = rms_norm(attended, weight(f"{prefix}.ffn_norm.weight"))
    gated = functional.silu(
        functional.linear(ffn_input, weight(f"{prefix}.feed_forward.w1.weight"))
    ) * functional.linear(ffn_input, weight(f"{prefix}.feed_forward.w3.weight"))
    expected = attended + functional.linear(gated, weight(f"{prefix}.feed_forward.w2.weight"))
    torch.testing.assert_close(actual, expected, rtol=5e-2, atol=5e-2)


def test_vision_post_craft_session_matches_source_math() -> None:
    model_dir = os.environ.get("NEMOCHONK_MODEL_DIR")
    if model_dir is None:
        pytest.skip("set NEMOCHONK_MODEL_DIR to run the real-checkpoint fixture")
    root = Path(model_dir)
    patches = 512
    component = build_vision_post_graph(patches=patches)
    resolver = NemoChonkWeightResolver(root, component.registry)
    session = Session(WeightStore(resolver), dtype=torch.float16)

    def weight(name: str) -> torch.Tensor:
        return torch.from_numpy(resolver.read_checkpoint(name).astype(np.float16))

    grid_h, grid_w = 16, 32
    indices = []
    for row in range(grid_h // 2):
        for col in range(grid_w // 2):
            for dr in range(2):
                for dc in range(2):
                    indices.append((row * 2 + dr) * grid_w + col * 2 + dc)
    merge_indices = torch.tensor(indices, dtype=torch.int32).reshape(-1, 4)
    generator = torch.Generator().manual_seed(37)
    features = torch.randn((1, patches, 2048), generator=generator, dtype=torch.float16)
    torch.set_num_threads(4)
    actual_normed, actual_embeds = session.run(component.plan, features, data_inputs=(merge_indices,))

    variance = features.float().pow(2).mean(dim=-1, keepdim=True)
    normed = (features.float() * torch.rsqrt(variance + 1e-5)).to(torch.float16) * weight(
        "pre_mm_projector_norm.weight"
    )
    gathered = normed[:, merge_indices.long(), :]
    merged = gathered.transpose(2, 3).reshape(1, 128, 8192)
    merged = functional.linear(merged, weight("patch_merger.merging_layer.weight"))
    adapted = functional.gelu(
        functional.linear(merged, weight("vision_language_adapter.w_in.weight")), approximate="tanh"
    )
    adapted = functional.linear(adapted, weight("vision_language_adapter.w_out.weight"))
    torch.testing.assert_close(actual_normed, normed, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(actual_embeds, adapted, rtol=5e-2, atol=5e-2)


def test_mtp_probe_craft_session_matches_source_math() -> None:
    model_dir = os.environ.get("NEMOCHONK_MODEL_DIR")
    if model_dir is None:
        pytest.skip("set NEMOCHONK_MODEL_DIR to run the real-checkpoint fixture")
    root = Path(model_dir)
    context_length, valid_tokens, top_k = 1024, 800, 512
    component = build_mtp_probe_graph(context_length=context_length, top_k=top_k)
    resolver = NemoChonkWeightResolver(root, component.registry)
    session = Session(WeightStore(resolver), dtype=torch.float16)

    def weight(name: str) -> torch.Tensor:
        return torch.from_numpy(resolver.read_checkpoint(name).astype(np.float16))

    def rms_norm(value: torch.Tensor, scale: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
        variance = value.float().pow(2).mean(dim=-1, keepdim=True)
        return (value.float() * torch.rsqrt(variance + eps)).to(torch.float16) * scale

    def clamped_relu2(value: torch.Tensor) -> torch.Tensor:
        clamped = 16 * torch.tanh(value.float() / 16)
        activated = torch.relu(clamped)
        return (activated * activated).to(torch.float16)

    def layer_norm(value: torch.Tensor, scale: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        return functional.layer_norm(value, (scale.numel(),), scale, bias, eps=1e-6)

    prefix = "mtp_layers.0"
    generator = torch.Generator().manual_seed(41)
    inputs_embeds = torch.randn((1, 1, 3072), generator=generator, dtype=torch.float16)
    target_hidden = torch.randn((1, 1, 3072), generator=generator, dtype=torch.float16)
    context_hidden = torch.randn((valid_tokens, 3072), generator=generator, dtype=torch.float16)
    indexer_cache = torch.zeros((1, context_length, 128), dtype=torch.float16)
    indexer_cache[0, :valid_tokens] = layer_norm(
        functional.linear(context_hidden, weight(f"{prefix}.attention.indexer.wk.weight")),
        weight(f"{prefix}.attention.indexer.k_norm.weight"),
        weight(f"{prefix}.attention.indexer.k_norm.bias"),
    )
    key_cache = torch.zeros((1, context_length, 256), dtype=torch.float16)
    value_cache = torch.zeros_like(key_cache)
    key_cache[0, :valid_tokens] = functional.linear(context_hidden, weight(f"{prefix}.attention.wk.weight"))
    value_cache[0, :valid_tokens] = functional.linear(context_hidden, weight(f"{prefix}.attention.wv.weight"))
    score_mask = torch.full((1, 1, context_length), -65504.0, dtype=torch.float16)
    score_mask[:, :, :valid_tokens] = 0.0
    torch.set_num_threads(4)

    actual = session.run(
        component.plan,
        inputs_embeds,
        data_inputs=(target_hidden, key_cache, value_cache, indexer_cache, score_mask),
    )
    (
        actual_draft,
        actual_selected,
        actual_key,
        actual_value,
        actual_indexer_key,
        actual_router_scores,
        actual_router_indices,
    ) = actual

    projected = functional.linear(
        torch.cat(
            (
                rms_norm(inputs_embeds, weight("mtp_norm_e.weight")),
                rms_norm(target_hidden, weight("mtp_norm_h.weight")),
            ),
            dim=2,
        ),
        weight("mtp_linear.weight"),
    )
    attn_in = rms_norm(projected, weight(f"{prefix}.attention_norm.weight"))
    q_indexer = functional.linear(
        layer_norm(
            attn_in,
            weight(f"{prefix}.attention.indexer.q_input_norm.weight"),
            weight(f"{prefix}.attention.indexer.q_input_norm.bias"),
        ),
        weight(f"{prefix}.attention.indexer.wq_b.weight"),
    ).reshape(4, 128)
    indexer_weights = functional.linear(attn_in, weight(f"{prefix}.attention.indexer.weights_proj.weight")).reshape(
        4, 1
    )
    scores = torch.relu(q_indexer @ indexer_cache[0].transpose(0, 1)) * indexer_weights
    scores = scores.sum(dim=0).reshape(1, 1, context_length) * (1.0 / (128 * 4) ** 0.5)
    expected_selected = torch.topk(scores + score_mask, k=top_k, dim=-1, largest=True, sorted=True).indices
    actual_set = set(actual_selected[0, 0].tolist())
    expected_set = set(expected_selected[0, 0].tolist())
    assert len(actual_set & expected_set) / top_k >= 0.98
    indices = actual_selected[0, 0].long()
    selected_key = key_cache[:, indices].reshape(1, 1, top_k, 256)
    selected_value = value_cache[:, indices].reshape(1, 1, top_k, 256)
    selected_mask = score_mask[0, 0, indices].reshape(1, 1, 1, top_k)
    query = functional.linear(attn_in, weight(f"{prefix}.attention.wq.weight")).reshape(1, 1, 16, 256)
    attended = functional.scaled_dot_product_attention(
        query.transpose(1, 2), selected_key, selected_value, attn_mask=selected_mask, is_causal=False
    )
    attended = attended.transpose(1, 2).reshape(1, 1, 4096)
    attention_out = functional.linear(attended, weight(f"{prefix}.attention.wo.weight"))
    residual = projected + attention_out
    ffn_normed = rms_norm(residual, weight(f"{prefix}.ffn_norm.weight"))

    shortcut = rms_norm(projected, weight(f"{prefix}.shortcut_moe_pre_norm.weight"))
    logits = functional.linear(shortcut, weight(f"{prefix}.gate.weight"))
    router_scores = torch.sigmoid(logits)
    router_keys = router_scores + weight(f"{prefix}.router_biases").reshape(1, 1, 512)
    expected_router_indices = torch.topk(router_keys, 10, dim=-1, largest=True, sorted=True).indices
    weight_map = json.loads((root / "consolidated.safetensors.index.json").read_text())["weight_map"]
    expert_weights = {}
    for projection in ("w1", "w2"):
        key = f"{prefix}.experts.0.{projection}"
        with safe_open(root / weight_map[f"{key}.weight"], framework="numpy") as shard:
            packed = shard.get_tensor(f"{key}.weight")
            scales = shard.get_tensor(f"{key}.weight_scale")
        expert_weights[projection] = torch.from_numpy(dequantize_mxfp4(packed, scales, out_dtype=np.float16))
    latent = functional.linear(shortcut, weight(f"{prefix}.routed_expert_down_proj.weight"))
    expert_out = functional.linear(clamped_relu2(functional.linear(latent, expert_weights["w1"])), expert_weights["w2"])
    routed = functional.linear(
        rms_norm(expert_out, weight(f"{prefix}.routed_expert_norm.weight")),
        weight(f"{prefix}.routed_expert_up_proj.weight"),
    )
    shared = functional.linear(
        clamped_relu2(functional.linear(ffn_normed, weight(f"{prefix}.shared_experts.w1.weight"))),
        weight(f"{prefix}.shared_experts.w2.weight"),
    )
    expected_draft = rms_norm(residual + routed + shared, weight("mtp_norm.weight"))

    assert torch.equal(torch.sort(actual_router_indices[0, 0]).values, torch.sort(expected_router_indices[0, 0]).values)
    torch.testing.assert_close(actual_router_scores, router_scores, rtol=2e-3, atol=2e-3)
    torch.testing.assert_close(
        actual_key, functional.linear(attn_in, weight(f"{prefix}.attention.wk.weight")), rtol=2e-2, atol=2e-2
    )
    torch.testing.assert_close(
        actual_value, functional.linear(attn_in, weight(f"{prefix}.attention.wv.weight")), rtol=2e-2, atol=2e-2
    )
    expected_indexer_key = layer_norm(
        functional.linear(attn_in, weight(f"{prefix}.attention.indexer.wk.weight")),
        weight(f"{prefix}.attention.indexer.k_norm.weight"),
        weight(f"{prefix}.attention.indexer.k_norm.bias"),
    )
    torch.testing.assert_close(actual_indexer_key, expected_indexer_key, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(actual_draft, expected_draft, rtol=8e-2, atol=8e-2)


def test_dense_block_probe_matches_source_math() -> None:
    model_dir = os.environ.get("NEMOCHONK_MODEL_DIR")
    if model_dir is None:
        pytest.skip("set NEMOCHONK_MODEL_DIR to run the real-checkpoint fixture")
    root = Path(model_dir)
    component = build_dense_block_probe_graph(sequence_length=1)
    resolver = NemoChonkWeightResolver(root, component.registry)
    session = Session(WeightStore(resolver), dtype=torch.float16)

    def weight(name: str) -> torch.Tensor:
        return torch.from_numpy(resolver.read_checkpoint(name).astype(np.float16))

    def rms_norm(value: torch.Tensor, scale: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
        variance = value.float().pow(2).mean(dim=-1, keepdim=True)
        return (value.float() * torch.rsqrt(variance + eps)).to(torch.float16) * scale

    def wide_read(streams: torch.Tensor, prefix: str) -> torch.Tensor:
        residuals = streams.reshape(1, 1, 3, 3072)
        read_logit = weight(f"{prefix}.reader.read_logit")
        factors = torch.sigmoid(read_logit.float()).to(torch.float16).reshape(1, 1, 3, 1)
        return (residuals * factors).sum(dim=2)

    def wide_write(streams: torch.Tensor, update: torch.Tensor, prefix: str) -> torch.Tensor:
        residuals = streams.reshape(1, 1, 3, 3072)
        write = (2 * torch.sigmoid(weight(f"{prefix}.writer.write_logit").float())).to(torch.float16)
        retention = (1 - 0.1 * torch.sigmoid(-weight(f"{prefix}.writer.discount.retention_logit").float())).to(
            torch.float16
        )
        result = residuals * retention.reshape(1, 1, 3, 1) + update.unsqueeze(2) * write.reshape(1, 1, 3, 1)
        return result.reshape(1, 1, 9216)

    generator = torch.Generator().manual_seed(43)
    streams = torch.randn((1, 1, 9216), generator=generator, dtype=torch.float16)
    current = torch.ones((1,), dtype=torch.int32)
    ports = GDPCachePorts(
        conv=torch.zeros((1, 16896, 4), dtype=torch.float16),
        state=torch.zeros((1, 24, 128, 64), dtype=torch.float16),
    )
    torch.set_num_threads(4)
    actual_streams, actual_conv, actual_state = session.run(
        component.plan,
        streams,
        stage_inputs={1: tir.StageInputs((ports,))},
        data_inputs=(current,),
    )

    mixer_in = rms_norm(wide_read(streams, "layers.0.attention_connection"), weight("layers.0.attention_norm.weight"))
    prefix = "layers.0.attention"
    q = functional.linear(mixer_in, weight(f"{prefix}.wq.weight"))
    k = functional.linear(mixer_in, weight(f"{prefix}.wk.weight"))
    v = functional.linear(mixer_in, weight(f"{prefix}.wv.weight"))
    gate = functional.linear(mixer_in, weight(f"{prefix}.wo_gate.weight")).reshape(1, 1, 24, 64)
    decay = functional.linear(mixer_in, weight(f"{prefix}.w_decay.weight"))
    beta = functional.linear(mixer_in, weight(f"{prefix}.w_beta.weight")).reshape(1, 1, 24, 3)
    mixed = torch.cat((q, k, v), dim=2).transpose(1, 2)
    cache_input = torch.cat((ports.conv, mixed), dim=2)
    conv_weight = torch.cat(
        (weight(f"{prefix}.q_conv1d.weight"), weight(f"{prefix}.k_conv1d.weight"), weight(f"{prefix}.v_conv1d.weight")),
        dim=0,
    )
    convolved = functional.silu(sum(cache_input[:, :, 1 + index] * conv_weight[:, index] for index in range(4)))
    query = (
        functional.normalize(
            convolved[:, :3072].reshape(1, 1, 24, 128).transpose(1, 2).float(), p=2, dim=-1, eps=5e-5
        )
        * (128**-0.5)
    ).to(torch.float16)
    key = functional.normalize(convolved[:, 3072:12288].reshape(1, 1, 24, 3, 128).float(), p=2, dim=-1, eps=5e-5).to(
        torch.float16
    )
    value = convolved[:, 12288:].reshape(1, 1, 24, 3, 64)
    log_decay = (
        -weight(f"{prefix}.decay.A_log").float().exp()
        * functional.softplus(decay.float() + weight(f"{prefix}.decay.dt_bias").float())
    ).reshape(1, 24, 1)
    state = ports.state.clone()
    for index in range(3):
        update_key = key[:, :, :, index].reshape(1, 24, 1, 128)
        update_value = value[:, :, :, index].reshape(1, 24, 1, 64)
        update_beta = beta[:, :, :, index].float().sigmoid().reshape(1, 24, 1, 1)
        step_decay = log_decay if index == 0 else torch.zeros_like(log_decay)
        next_state = state.float() * step_decay.exp()[..., None]
        residual = (update_value.float() - update_key.float() @ next_state) * update_beta
        state = (next_state + update_key.float().transpose(-1, -2) @ residual).to(torch.float16)
    core = (state * query.reshape(1, 24, 128, 1)).sum(dim=2, keepdim=True).transpose(1, 2)
    core = core * functional.silu(gate)
    variance = core.float().pow(2).mean(dim=-1, keepdim=True)
    core = (core.float() * torch.rsqrt(variance + 1e-5)).to(torch.float16) * weight(f"{prefix}.o_norm.weight").reshape(
        24, 64
    )
    attn_out = functional.linear(core.reshape(1, 1, 1536), weight(f"{prefix}.wo.weight"))
    after_attn = wide_write(streams, attn_out, "layers.0.attention_connection")
    ffn_in = rms_norm(wide_read(after_attn, "layers.1.ffn_connection"), weight("layers.1.ffn_norm.weight"))
    dense = functional.linear(ffn_in, weight("layers.1.ffn.ffn.w1.weight"))
    activated = torch.relu(16 * torch.tanh(dense.float() / 16))
    activated = (activated * activated).to(torch.float16)
    ffn_out = functional.linear(activated, weight("layers.1.ffn.ffn.w2.weight"))
    expected_streams = wide_write(after_attn, ffn_out, "layers.1.ffn_connection")

    assert actual_conv.shape == (1, 16896, 4)
    torch.testing.assert_close(actual_state, state, rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(actual_streams, expected_streams, rtol=8e-2, atol=8e-2)


def test_head_probe_matches_source_math() -> None:
    model_dir = os.environ.get("NEMOCHONK_MODEL_DIR")
    if model_dir is None:
        pytest.skip("set NEMOCHONK_MODEL_DIR to run the real-checkpoint fixture")
    root = Path(model_dir)
    component = build_head_probe_graph()
    resolver = NemoChonkWeightResolver(root, component.registry)
    session = Session(WeightStore(resolver), dtype=torch.float16)

    def weight(name: str) -> torch.Tensor:
        return torch.from_numpy(resolver.read_checkpoint(name).astype(np.float16))

    generator = torch.Generator().manual_seed(47)
    streams = torch.randn((1, 1, 9216), generator=generator, dtype=torch.float16)
    torch.set_num_threads(4)
    actual = session.run(component.plan, streams)

    residuals = streams.reshape(1, 1, 3, 3072)
    read_logit = weight("wide_residual_readout.read_logit")
    factors = torch.sigmoid(read_logit.float()).to(torch.float16).reshape(1, 1, 3, 1)
    mixed = (residuals * factors).sum(dim=2)
    variance = mixed.float().pow(2).mean(dim=-1, keepdim=True)
    normed = (mixed.float() * torch.rsqrt(variance + 1e-5)).to(torch.float16) * weight("norm.weight")
    expected = functional.linear(normed, weight("output.weight"))
    assert actual.shape == (1, 1, 262144)
    torch.testing.assert_close(actual, expected, rtol=5e-2, atol=5e-2)

@contextmanager
def _torch_weightref_matmul():
    original = dispatch._torch[MatMul.__call__]

    def patched(context, self, a, b):
        if isinstance(a, WeightRef) or isinstance(b, WeightRef):
            if isinstance(a, WeightRef):
                with context.acquire(a, context.dtype or torch.float16) as resolved_a:
                    return patched(context, self, resolved_a, b)
            with context.acquire(b, context.dtype or a.dtype) as resolved_b:
                return original(context, self, a, resolved_b)
        return original(context, self, a, b)

    dispatch._torch[MatMul.__call__] = patched
    try:
        yield
    finally:
        dispatch._torch[MatMul.__call__] = original


def _stage_probe_graph(
    name: str,
    model: torch.nn.Module,
    inputs: dict[str, tir.TensorSpec],
    outputs: dict[str, tir.TensorSpec],
    *,
    prefill_eye_rows: int | None = None,
    verify_context_length: int | None = None,
) -> ComponentGraph:
    builder = GraphBuilder(4)
    if prefill_eye_rows is not None:
        register_prefill_constants(builder.bindings.registry, eye_rows=prefill_eye_rows)
        builder.bindings.registry.register_constant(
            "nemochonk.one_i32",
            shape=(1,),
            dtype="int32",
            builder=_ArrayConstant(np.array([1], dtype=np.int32)),
        )
    if verify_context_length is not None:
        from tiiny_export.exporters.llm.nemochonk.craft.verify import _register_constants

        _register_constants(builder, verify_context_length)
    stage = builder.stage(model, prefix="")
    graph = tir.GraphBuilder(inputs)
    result = graph.call(stage, *graph.inputs, outputs=len(outputs))
    values = (result,) if len(outputs) == 1 else result
    return builder.finish(name, "llm", graph.build(dict(zip(outputs, values, strict=True))), inputs, outputs)


def _gdp_source_steps(
    weight,
    hidden_seq: torch.Tensor,
    conv: torch.Tensor,
    state: torch.Tensor,
    prefix: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    conv_weight = torch.cat(
        (weight(f"{prefix}.q_conv1d.weight"), weight(f"{prefix}.k_conv1d.weight"), weight(f"{prefix}.v_conv1d.weight")),
        dim=0,
    )
    outputs = []
    current_conv = conv
    current_state = state
    for token in range(hidden_seq.shape[1]):
        hidden = hidden_seq[:, token : token + 1]
        q = functional.linear(hidden, weight(f"{prefix}.wq.weight"))
        k = functional.linear(hidden, weight(f"{prefix}.wk.weight"))
        v = functional.linear(hidden, weight(f"{prefix}.wv.weight"))
        gate = functional.linear(hidden, weight(f"{prefix}.wo_gate.weight")).reshape(1, 1, 24, 64)
        decay = functional.linear(hidden, weight(f"{prefix}.w_decay.weight"))
        beta = functional.linear(hidden, weight(f"{prefix}.w_beta.weight")).reshape(1, 1, 24, 3)
        mixed = torch.cat((q, k, v), dim=2).transpose(1, 2)
        cache_input = torch.cat((current_conv, mixed), dim=2)
        current_conv = cache_input[:, :, 1:5]
        convolved = functional.silu(
            sum(cache_input[:, :, 1 + index] * conv_weight[:, index] for index in range(4))
        )
        query = (
            functional.normalize(
                convolved[:, :3072].reshape(1, 1, 24, 128).transpose(1, 2).float(), p=2, dim=-1, eps=5e-5
            )
            * (128**-0.5)
        ).to(torch.float16)
        key = functional.normalize(
            convolved[:, 3072:12288].reshape(1, 1, 24, 3, 128).float(), p=2, dim=-1, eps=5e-5
        ).to(torch.float16)
        value = convolved[:, 12288:].reshape(1, 1, 24, 3, 64)
        log_decay = (
            -weight(f"{prefix}.decay.A_log").float().exp()
            * functional.softplus(decay.float() + weight(f"{prefix}.decay.dt_bias").float())
        ).reshape(1, 24, 1)
        for index in range(3):
            update_key = key[:, :, :, index].reshape(1, 24, 1, 128)
            update_value = value[:, :, :, index].reshape(1, 24, 1, 64)
            update_beta = beta[:, :, :, index].float().sigmoid().reshape(1, 24, 1, 1)
            step_decay = log_decay if index == 0 else torch.zeros_like(log_decay)
            next_state = current_state.float() * step_decay.exp()[..., None]
            residual = (update_value.float() - update_key.float() @ next_state) * update_beta
            current_state = (next_state + update_key.float().transpose(-1, -2) @ residual).to(torch.float16)
        core = (current_state * query.reshape(1, 24, 128, 1)).sum(dim=2, keepdim=True).transpose(1, 2)
        core = core * functional.silu(gate)
        variance = core.float().pow(2).mean(dim=-1, keepdim=True)
        core = (core.float() * torch.rsqrt(variance + 1e-5)).to(torch.float16) * weight(
            f"{prefix}.o_norm.weight"
        ).reshape(24, 64)
        outputs.append(functional.linear(core.reshape(1, 1, 1536), weight(f"{prefix}.wo.weight")))
    return torch.cat(outputs, dim=1), current_conv, current_state


def test_real_gdp_prefill_matches_sequential_source_math() -> None:
    model_dir = os.environ.get("NEMOCHONK_MODEL_DIR")
    if model_dir is None:
        pytest.skip("set NEMOCHONK_MODEL_DIR to run the real-checkpoint fixture")
    root = Path(model_dir)
    sequence = 64
    inputs = {
        "hidden": tir.TensorSpec((1, sequence, 3072)),
        "conv": tir.TensorSpec((1, 16896, 4)),
        "state": tir.TensorSpec((1, 24, 128, 64)),
        "linear_mask": tir.TensorSpec((1, sequence)),
        "valid_len": tir.TensorSpec((1,), "int32"),
        "probe": tir.TensorSpec((1, 24, 2, 64, 128)),
    }
    outputs = {
        "output": tir.TensorSpec((1, sequence, 3072)),
        "conv": tir.TensorSpec((1, 16896, 4)),
        "state": tir.TensorSpec((1, 24, 128, 64)),
    }
    component = _stage_probe_graph(
        "gdp_prefill_probe",
        NemoChonkGDPAttentionPrefill(0, sequence_length=sequence, bits=4),
        inputs,
        outputs,
        prefill_eye_rows=24 * (3 * sequence // 64) * 8,
    )
    resolver = NemoChonkWeightResolver(root, component.registry)
    session = Session(WeightStore(resolver), dtype=torch.float16)

    def weight(name: str) -> torch.Tensor:
        return torch.from_numpy(resolver.read_checkpoint(name).astype(np.float16))

    generator = torch.Generator().manual_seed(53)
    hidden = torch.randn((1, sequence, 3072), generator=generator, dtype=torch.float16) * 0.05
    conv = torch.randn((1, 16896, 4), generator=generator, dtype=torch.float16) * 0.05
    state = torch.randn((1, 24, 128, 64), generator=generator, dtype=torch.float16) * 0.05
    mask = torch.ones((1, sequence), dtype=torch.float16)
    valid_len = torch.tensor([sequence], dtype=torch.int32)
    probe = torch.from_numpy(
        np.tile(np.eye(128, dtype=np.float16), (24, 1, 1)).reshape(1, 24, 2, 64, 128)
    )
    torch.set_num_threads(4)
    # The Torch reference of GDRChunkScan writes its final state back into the
    # graph input buffer; keep the original state for the sequential oracle.
    with _torch_weightref_matmul():
        actual_out, actual_conv, actual_state = session.run(
            component.plan, hidden, data_inputs=(conv.clone(), state.clone(), mask, valid_len, probe)
        )
    expected_out, expected_conv, expected_state = _gdp_source_steps(
        weight, hidden, conv, state, "layers.0.attention"
    )
    torch.testing.assert_close(actual_conv, expected_conv, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(actual_state, expected_state, rtol=2e-2, atol=2e-3)
    # The chunk scan keeps its state in FP32 between chunks while the sequential
    # oracle mirrors decode's FP16 state rounding, so allow FP16 accumulation noise.
    torch.testing.assert_close(actual_out, expected_out, rtol=2e-2, atol=2e-3)
    partial = 24
    partial_hidden = torch.zeros_like(hidden)
    partial_hidden[:, :partial] = hidden[:, :partial]
    partial_mask = torch.zeros_like(mask)
    partial_mask[0, :partial] = 1
    with _torch_weightref_matmul():
        partial_out, partial_conv, partial_state = session.run(
            component.plan,
            partial_hidden,
            data_inputs=(conv.clone(), state.clone(), partial_mask, torch.tensor([partial], dtype=torch.int32), probe),
        )
    expected_partial_out, expected_partial_conv, expected_partial_state = _gdp_source_steps(
        weight, partial_hidden[:, :partial], conv, state, "layers.0.attention"
    )
    torch.testing.assert_close(partial_conv, expected_partial_conv, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(partial_state, expected_partial_state, rtol=2e-2, atol=2e-3)
    torch.testing.assert_close(partial_out[:, :partial], expected_partial_out, rtol=2e-2, atol=2e-3)
    changed = hidden.clone()
    changed[:, 1] = torch.randn((1, 3072), generator=generator, dtype=torch.float16) * 0.5
    with _torch_weightref_matmul():
        changed_out, _, _ = session.run(
            component.plan,
            changed,
            data_inputs=(conv.clone(), state.clone(), mask, valid_len, probe),
        )
    assert torch.equal(changed_out[:, :1], actual_out[:, :1])



def test_real_dense_dsa_verify_matches_source_and_is_causal() -> None:
    model_dir = os.environ.get("NEMOCHONK_MODEL_DIR")
    if model_dir is None:
        pytest.skip("set NEMOCHONK_MODEL_DIR to run the real-checkpoint fixture")
    root = Path(model_dir)
    past, context, sequence = 16, 1024, 4
    inputs = {
        "hidden": tir.TensorSpec((1, sequence, 3072)),
        "key_cache": tir.TensorSpec((1, 1, context, 256)),
        "value_cache": tir.TensorSpec((1, 1, context, 256)),
        "past_len": tir.TensorSpec((1,), "int32"),
        "current_len": tir.TensorSpec((1,), "int32"),
        "one_i32": tir.TensorSpec((1,), "int32"),
        "slot_index": tir.TensorSpec((1, 1, context, 1), "int32"),
    }
    outputs = {"output": tir.TensorSpec((1, sequence, 3072))}
    component = _stage_probe_graph(
        "dense_dsa_verify_probe",
        NemoChonkDenseDSAAttentionVerify(5, sequence_length=sequence, bits=4, context_length=context),
        inputs,
        outputs,
    )
    resolver = NemoChonkWeightResolver(root, component.registry)
    session = Session(WeightStore(resolver), dtype=torch.float16)

    def weight(name: str) -> torch.Tensor:
        return torch.from_numpy(resolver.read_checkpoint(name).astype(np.float16))

    generator = torch.Generator().manual_seed(67)
    hidden = torch.randn((1, sequence, 3072), generator=generator, dtype=torch.float16) * 0.05
    key_cache = torch.randn((1, 1, context, 256), generator=generator, dtype=torch.float16) * 0.05
    value_cache = torch.randn((1, 1, context, 256), generator=generator, dtype=torch.float16) * 0.05
    past_len = torch.tensor([past], dtype=torch.int32)
    current_len = torch.tensor([sequence], dtype=torch.int32)
    one_i32 = torch.tensor([1], dtype=torch.int32)
    slot_index = torch.arange(context, dtype=torch.int32).reshape(1, 1, context, 1)
    torch.set_num_threads(4)
    original_key_cache = key_cache.clone()
    original_value_cache = value_cache.clone()
    actual = session.run(
        component.plan,
        hidden,
        data_inputs=(key_cache.clone(), value_cache.clone(), past_len, current_len, one_i32, slot_index),
    )
    prefix = "layers.5.attention"
    query = functional.linear(hidden, weight(f"{prefix}.wq.weight")).reshape(1, sequence, 16, 256)
    new_key = functional.linear(hidden, weight(f"{prefix}.wk.weight")).reshape(1, sequence, 256)
    new_value = functional.linear(hidden, weight(f"{prefix}.wv.weight")).reshape(1, sequence, 256)
    total = past + sequence
    keys = original_key_cache[0, 0, :total].float().clone()
    values = original_value_cache[0, 0, :total].float().clone()
    keys[past:] = new_key[0].float()
    values[past:] = new_value[0].float()
    query = query.transpose(1, 2).float()
    scores = torch.einsum("bhtd,kd->bhtk", query, keys) * (256**-0.5)
    causal = torch.zeros((sequence, total), dtype=torch.bool)
    for token in range(sequence):
        causal[token, : past + token + 1] = True
    scores = scores.masked_fill(~causal[None, None], float("-inf"))
    attended = (torch.softmax(scores, dim=-1) @ values[None, None]).transpose(1, 2)
    expected = functional.linear(
        attended.reshape(1, sequence, 4096).to(torch.float16), weight(f"{prefix}.wo.weight")
    )
    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-3)
    changed = hidden.clone()
    changed[:, 1] = torch.randn((1, 3072), generator=generator, dtype=torch.float16) * 0.5
    changed_out = session.run(
        component.plan,
        changed,
        data_inputs=(
            original_key_cache.clone(), original_value_cache.clone(), past_len, current_len, one_i32, slot_index
        ),
    )
    assert torch.equal(changed_out[:, :1], actual[:, :1])


def test_real_gdp_verify_matches_sequential_source_math() -> None:
    model_dir = os.environ.get("NEMOCHONK_MODEL_DIR")
    if model_dir is None:
        pytest.skip("set NEMOCHONK_MODEL_DIR to run the real-checkpoint fixture")
    root = Path(model_dir)
    sequence = 2
    inputs = {
        "hidden": tir.TensorSpec((1, sequence, 3072)),
        "conv": tir.TensorSpec((1, 16896, 4)),
        "state": tir.TensorSpec((1, 24, 128, 64)),
        "linear_mask": tir.TensorSpec((1, sequence)),
        "valid_len": tir.TensorSpec((1,), "int32"),
    }
    outputs = {
        "output": tir.TensorSpec((1, sequence, 3072)),
        "conv": tir.TensorSpec((1, 16896, 4)),
        "state": tir.TensorSpec((1, 24, 128, 64)),
        "conv0": tir.TensorSpec((1, 16896, 4)),
        "state0": tir.TensorSpec((1, 24, 128, 64)),
    }
    component = _stage_probe_graph(
        "gdp_verify_probe",
        NemoChonkGDPAttentionVerify(0, sequence_length=sequence, bits=4),
        inputs,
        outputs,
    )
    resolver = NemoChonkWeightResolver(root, component.registry)
    session = Session(WeightStore(resolver), dtype=torch.float16)

    def weight(name: str) -> torch.Tensor:
        return torch.from_numpy(resolver.read_checkpoint(name).astype(np.float16))

    generator = torch.Generator().manual_seed(59)
    hidden = torch.randn((1, sequence, 3072), generator=generator, dtype=torch.float16) * 0.05
    conv = torch.randn((1, 16896, 4), generator=generator, dtype=torch.float16) * 0.05
    state = torch.randn((1, 24, 128, 64), generator=generator, dtype=torch.float16) * 0.05
    mask = torch.ones((1, sequence), dtype=torch.float16)
    valid_len = torch.tensor([sequence], dtype=torch.int32)
    torch.set_num_threads(4)
    actual_out, actual_conv, actual_state, actual_conv0, actual_state0 = session.run(
        component.plan, hidden, data_inputs=(conv, state, mask, valid_len)
    )
    expected_out, expected_conv, expected_state = _gdp_source_steps(
        weight, hidden, conv, state, "layers.0.attention"
    )
    expected_out0, expected_conv0, expected_state0 = _gdp_source_steps(
        weight, hidden[:, :1], conv, state, "layers.0.attention"
    )
    torch.testing.assert_close(actual_conv0, expected_conv0, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(actual_state0, expected_state0, rtol=1e-2, atol=1e-3)
    torch.testing.assert_close(actual_conv, expected_conv, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(actual_state, expected_state, rtol=1e-2, atol=1e-3)
    torch.testing.assert_close(actual_out[:, :1], expected_out0, rtol=2e-2, atol=2e-3)
    torch.testing.assert_close(actual_out, expected_out, rtol=2e-2, atol=2e-3)
    partial_hidden = hidden.clone()
    partial_hidden[:, 1] = torch.randn((1, 3072), generator=generator, dtype=torch.float16) * 0.5
    partial_mask = torch.tensor([[1.0, 0.0]], dtype=torch.float16)
    partial_valid = torch.tensor([1], dtype=torch.int32)
    partial_out, partial_conv, partial_state, _, _ = session.run(
        component.plan, partial_hidden, data_inputs=(conv.clone(), state.clone(), partial_mask, partial_valid)
    )
    torch.testing.assert_close(partial_conv, expected_conv0, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(partial_state, expected_state0, rtol=1e-2, atol=1e-3)
    torch.testing.assert_close(partial_out[:, :1], expected_out0, rtol=2e-2, atol=2e-3)


def test_real_gdp_verify_batch4_exposes_prefix_states() -> None:
    model_dir = os.environ.get("NEMOCHONK_MODEL_DIR")
    if model_dir is None:
        pytest.skip("set NEMOCHONK_MODEL_DIR to run the real-checkpoint fixture")
    root = Path(model_dir)
    sequence = 4
    inputs = {
        "hidden": tir.TensorSpec((1, sequence, 3072)),
        "conv": tir.TensorSpec((1, 16896, 4)),
        "state": tir.TensorSpec((1, 24, 128, 64)),
        "linear_mask": tir.TensorSpec((1, sequence)),
        "valid_len": tir.TensorSpec((1,), "int32"),
    }
    output_names = (
        "output", "conv", "state", "conv0", "state0", "conv1", "state1", "conv2", "state2",
    )
    outputs = {
        "output": tir.TensorSpec((1, sequence, 3072)),
        "conv": tir.TensorSpec((1, 16896, 4)),
        "state": tir.TensorSpec((1, 24, 128, 64)),
        "conv0": tir.TensorSpec((1, 16896, 4)),
        "state0": tir.TensorSpec((1, 24, 128, 64)),
        "conv1": tir.TensorSpec((1, 16896, 4)),
        "state1": tir.TensorSpec((1, 24, 128, 64)),
        "conv2": tir.TensorSpec((1, 16896, 4)),
        "state2": tir.TensorSpec((1, 24, 128, 64)),
    }
    component = _stage_probe_graph(
        "gdp_verify_batch4_probe",
        NemoChonkGDPAttentionVerify(0, sequence_length=sequence, bits=4),
        inputs,
        outputs,
    )
    resolver = NemoChonkWeightResolver(root, component.registry)
    session = Session(WeightStore(resolver), dtype=torch.float16)

    def weight(name: str) -> torch.Tensor:
        return torch.from_numpy(resolver.read_checkpoint(name).astype(np.float16))

    generator = torch.Generator().manual_seed(59)
    hidden = torch.randn((1, sequence, 3072), generator=generator, dtype=torch.float16) * 0.05
    conv = torch.randn((1, 16896, 4), generator=generator, dtype=torch.float16) * 0.05
    state = torch.randn((1, 24, 128, 64), generator=generator, dtype=torch.float16) * 0.05
    mask = torch.ones((1, sequence), dtype=torch.float16)
    torch.set_num_threads(4)
    valid = torch.tensor([sequence], dtype=torch.int32)
    result = session.run(component.plan, hidden, data_inputs=(conv, state, mask, valid))
    actual = dict(zip(output_names, result, strict=True))
    expected = [
        _gdp_source_steps(weight, hidden[:, :prefix], conv, state, "layers.0.attention")
        for prefix in range(1, sequence + 1)
    ]
    for index in range(sequence - 1):
        out, conv_k, state_k = expected[index]
        torch.testing.assert_close(actual["output"][:, : index + 1], out, rtol=2e-2, atol=2e-3)
        torch.testing.assert_close(actual[f"conv{index}"], conv_k, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(actual[f"state{index}"], state_k, rtol=2e-2, atol=2e-3)
    out, conv_k, state_k = expected[-1]
    torch.testing.assert_close(actual["output"], out, rtol=2e-2, atol=2e-3)
    torch.testing.assert_close(actual["conv"], conv_k, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(actual["state"], state_k, rtol=2e-2, atol=2e-3)


@pytest.mark.parametrize("sequence", [2, 8])
def test_real_dense_dsa_prefill_matches_source_math(sequence: int) -> None:
    model_dir = os.environ.get("NEMOCHONK_MODEL_DIR")
    if model_dir is None:
        pytest.skip("set NEMOCHONK_MODEL_DIR to run the real-checkpoint fixture")
    root = Path(model_dir)
    past, context = 16, 1024
    inputs = {
        "hidden": tir.TensorSpec((1, sequence, 3072)),
        "key_cache": tir.TensorSpec((1, 1, context, 256)),
        "value_cache": tir.TensorSpec((1, 1, context, 256)),
        "past_len": tir.TensorSpec((1,), "int32"),
        "current_len": tir.TensorSpec((1,), "int32"),
    }
    outputs = {"output": tir.TensorSpec((1, sequence, 3072))}
    component = _stage_probe_graph(
        "dense_dsa_prefill_probe",
        NemoChonkDenseDSAAttentionPrefill(5, sequence_length=sequence, bits=4, context_length=context),
        inputs,
        outputs,
    )
    resolver = NemoChonkWeightResolver(root, component.registry)
    session = Session(WeightStore(resolver), dtype=torch.float16)

    def weight(name: str) -> torch.Tensor:
        return torch.from_numpy(resolver.read_checkpoint(name).astype(np.float16))

    generator = torch.Generator().manual_seed(61)
    hidden = torch.randn((1, sequence, 3072), generator=generator, dtype=torch.float16) * 0.05
    key_cache = torch.randn((1, 1, context, 256), generator=generator, dtype=torch.float16) * 0.05
    value_cache = torch.randn((1, 1, context, 256), generator=generator, dtype=torch.float16) * 0.05
    past_len = torch.tensor([past], dtype=torch.int32)
    current_len = torch.tensor([sequence], dtype=torch.int32)
    torch.set_num_threads(4)
    # KVCache writes into the passed cache buffers; keep the pre-call snapshots
    # for the independent source oracle.
    original_key_cache = key_cache.clone()
    original_value_cache = value_cache.clone()
    actual = session.run(
        component.plan,
        hidden,
        data_inputs=(key_cache.clone(), value_cache.clone(), past_len, current_len),
    )
    prefix = "layers.5.attention"
    query = functional.linear(hidden, weight(f"{prefix}.wq.weight")).reshape(1, sequence, 16, 256)
    new_key = functional.linear(hidden, weight(f"{prefix}.wk.weight")).reshape(1, sequence, 256)
    new_value = functional.linear(hidden, weight(f"{prefix}.wv.weight")).reshape(1, sequence, 256)
    total = past + sequence
    keys = original_key_cache[0, 0, :total].float().clone()
    values = original_value_cache[0, 0, :total].float().clone()
    keys[past:] = new_key[0].float()
    values[past:] = new_value[0].float()
    query = query.transpose(1, 2).float()
    scores = torch.einsum("bhtd,kd->bhtk", query, keys) * (256**-0.5)
    causal = torch.zeros((sequence, total), dtype=torch.bool)
    for token in range(sequence):
        causal[token, : past + token + 1] = True
    scores = scores.masked_fill(~causal[None, None], float("-inf"))
    attended = (torch.softmax(scores, dim=-1) @ values[None, None]).transpose(1, 2)
    expected = functional.linear(
        attended.reshape(1, sequence, 4096).to(torch.float16), weight(f"{prefix}.wo.weight")
    )
    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-3)
