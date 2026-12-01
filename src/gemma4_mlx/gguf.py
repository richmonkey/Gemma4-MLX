"""Gemma 4 E2B-it GGUF 的元数据和权重布局。"""

import math
from collections.abc import Mapping

import mlx.core as mx


_MODEL_NAMES = {
    "token_embd": "embed_tokens",
    "output_norm": "norm",
    "per_layer_token_embd": "ple.embed_tokens_per_layer",
    "per_layer_model_proj": "ple.per_layer_model_projection",
    "per_layer_proj_norm": "ple.per_layer_projection_norm",
}
_LAYER_NAMES = {
    "attn_q": "self_attn.q_proj",
    "attn_k": "self_attn.k_proj",
    "attn_v": "self_attn.v_proj",
    "attn_output": "self_attn.o_proj",
    "attn_q_norm": "self_attn.q_norm",
    "attn_k_norm": "self_attn.k_norm",
    "attn_norm": "input_layernorm",
    "post_attention_norm": "post_attention_layernorm",
    "ffn_norm": "pre_feedforward_layernorm",
    "post_ffw_norm": "post_feedforward_layernorm",
    "ffn_gate": "mlp.gate_proj",
    "ffn_up": "mlp.up_proj",
    "ffn_down": "mlp.down_proj",
    "inp_gate": "ple.per_layer_input_gate",
    "proj": "ple.per_layer_projection",
    "post_norm": "ple.post_per_layer_input_norm",
}


def gguf_value(metadata: Mapping, key: str):
    """将 MLX 返回的元数据标量和数组转为 Python 值。"""
    if key not in metadata:
        raise ValueError(f"Missing GGUF metadata: {key}")
    value = metadata[key]
    return value.tolist() if isinstance(value, mx.array) else value


def gguf_text_config(metadata: Mapping, rope_factors: mx.array | None) -> dict:
    """从 GGUF 元数据构造当前 E2B 解码器使用的配置。"""
    def positive_int(name):
        key = "gemma4." + name
        value = gguf_value(metadata, key)
        if type(value) is not int or value <= 0:
            raise ValueError(f"Expected a positive integer for GGUF metadata: {key}")
        return value

    def positive_float(name):
        key = "gemma4." + name
        value = gguf_value(metadata, key)
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"Expected a positive finite number for GGUF metadata: {key}")
        return value

    if gguf_value(metadata, "general.architecture") != "gemma4":
        raise ValueError("Expected the gemma4 GGUF architecture")
    if gguf_value(metadata, "general.type") != "model" or gguf_value(metadata, "general.file_type") != 2:
        raise ValueError("Expected a Gemma 4 Q4_0 GGUF model")

    layers = positive_int("block_count")
    hidden = positive_int("embedding_length")
    ple_dim = positive_int("embedding_length_per_layer_input")
    shared = positive_int("attention.shared_kv_layers")
    vocab = gguf_value(metadata, "tokenizer.ggml.tokens")
    if (layers, hidden, ple_dim, shared) != (35, 1536, 256, 20) or (
        not isinstance(vocab, list) or len(vocab) != 262144
    ):
        raise ValueError("Expected the Gemma 4 E2B text layout in GGUF metadata")

    heads = positive_int("attention.head_count")
    kv_heads = positive_int("attention.head_count_kv")
    head_dim = positive_int("attention.key_length_swa")
    global_dim = positive_int("attention.key_length")
    if (
        heads % kv_heads
        or head_dim != positive_int("attention.value_length_swa")
        or global_dim != positive_int("attention.value_length")
        or head_dim != positive_int("rope.dimension_count_swa")
        or global_dim != positive_int("rope.dimension_count")
        or head_dim % 2 or global_dim % 2
    ):
        raise ValueError("Unsupported GGUF attention head or RoPE dimensions")

    pattern = gguf_value(metadata, "gemma4.attention.sliding_window_pattern")
    if not isinstance(pattern, list) or len(pattern) != layers or not all(
        type(value) is bool for value in pattern
    ):
        raise ValueError("Invalid GGUF gemma4.attention.sliding_window_pattern")
    widths = gguf_value(metadata, "gemma4.feed_forward_length")
    if not isinstance(widths, list) or len(widths) != layers or not all(
        type(width) is int and width > 0 for width in widths
    ):
        raise ValueError("Invalid GGUF gemma4.feed_forward_length")
    first_shared = layers - shared
    width = widths[0]
    if widths != [width] * first_shared + [2 * width] * shared:
        raise ValueError("Expected GGUF feedforward width to double at the shared K/V layers")

    if rope_factors is None or rope_factors.shape != (global_dim // 2,) or rope_factors.dtype != mx.float32:
        raise ValueError("Expected GGUF rope_freqs.weight with one FP32 factor per global RoPE pair")
    factors = rope_factors.tolist()
    rotated = factors.count(1.0)
    inactive = mx.array(1e30, dtype=mx.float32).item()
    if not 0 < rotated < len(factors) or factors != [1.0] * rotated + [inactive] * (len(factors) - rotated):
        raise ValueError("Invalid GGUF rope_freqs.weight for proportional RoPE")

    return {
        "num_hidden_layers": layers,
        "hidden_size": hidden,
        "intermediate_size": width,
        "use_double_wide_mlp": True,
        "num_kv_shared_layers": shared,
        "hidden_size_per_layer_input": ple_dim,
        "vocab_size": len(vocab),
        "vocab_size_per_layer_input": len(vocab),
        "layer_types": ["sliding_attention" if local else "full_attention" for local in pattern],
        "num_attention_heads": heads,
        "num_key_value_heads": kv_heads,
        "head_dim": head_dim,
        "global_head_dim": global_dim,
        "sliding_window": positive_int("attention.sliding_window"),
        "rms_norm_eps": positive_float("attention.layer_norm_rms_epsilon"),
        "final_logit_softcapping": positive_float("final_logit_softcapping"),
        "hidden_activation": "gelu_pytorch_tanh",
        "tie_word_embeddings": True,
        "attention_bias": False,
        "rope_parameters": {
            "sliding_attention": {
                "rope_type": "default",
                "rope_theta": positive_float("rope.freq_base_swa"),
            },
            "full_attention": {
                "rope_type": "proportional",
                "rope_theta": positive_float("rope.freq_base"),
                "partial_rotary_factor": rotated / len(factors),
            },
        },
    }


def map_gguf_weights(weights: Mapping[str, mx.array]) -> dict[str, mx.array]:
    """映射 GGUF 文本参数名，保留量化参数名和矩阵轴序。"""
    mapped = {}
    for name, tensor in weights.items():
        if name == "rope_freqs.weight":
            continue
        base, _, parameter = name.rpartition(".")
        if base in _MODEL_NAMES:
            mapped[f"{_MODEL_NAMES[base]}.{parameter}"] = tensor
            continue
        parts = base.split(".")
        if len(parts) == 3 and parts[0] == "blk" and parts[1].isascii() and parts[1].isdecimal():
            _, index, module = parts
            if module == "layer_output_scale" and parameter == "weight":
                mapped[f"layers.{index}.layer_scalar"] = tensor
                continue
            if module in _LAYER_NAMES:
                mapped[f"layers.{index}.{_LAYER_NAMES[module]}.{parameter}"] = tensor
                continue
        raise ValueError(f"Unexpected GGUF tensor: {name}")
    return mapped


def gguf_weight_dtype(name: str, template: mx.array) -> mx.Dtype:
    if template.dtype == mx.uint32:
        return mx.uint32
    if name.endswith((".scales", ".biases")) or name == "ple.per_layer_model_projection.weight":
        return mx.float16
    return mx.float32
