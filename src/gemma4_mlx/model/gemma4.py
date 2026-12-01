"""Gemma 4 E2B-it 文本模型的完整前向计算。"""

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn

from ..cache import KVCache
from ..gguf import gguf_text_config, gguf_weight_dtype, map_gguf_weights
from ..weights import GemmaWeightsLoader
from .decoder import Gemma4DecoderLayer
from .layers import Embedding, RMSNorm
from .ple import Gemma4PLE


class Gemma4Model(nn.Module):
    """用 checkpoint 的 text_config 构造文本模型。

    输入形状为 [batch, tokens]，默认返回 [batch, tokens, vocab_size]。
    输出头通过 `embed_tokens.as_linear` 使用同一张词嵌入表。
    同一次前向中，共享层复用同类型最后一个非共享层的 K/V。
    """

    @classmethod
    def from_pretrained(cls, model_path: str | Path) -> "Gemma4Model":
        """加载本地 BF16、MLX 4-bit 或单文件 GGUF checkpoint。"""
        path = Path(model_path)
        if path.suffix.lower() == ".gguf" and not path.is_dir():
            model, _ = cls._from_gguf(path)
            return model
        loader = GemmaWeightsLoader()
        weights = loader.map_weights(loader.load(path))
        directory = path if path.is_dir() else path.parent
        config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        model = cls(config.get("text_config", config))
        quantization = loader.quantization_options(config)
        if quantization:
            model._omit_shared_kv_parameters(weights)
            nn.quantize(model, **quantization)
        loader.validate_weights(model, weights)
        model.load_weights(list(weights.items()), strict=True)
        return model

    @classmethod
    def _from_gguf(cls, path: Path) -> tuple["Gemma4Model", dict]:
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint weights not found: {path}")
        tensors, metadata = mx.load(path, format="gguf", return_metadata=True, stream=mx.cpu)
        config = gguf_text_config(metadata, tensors.get("rope_freqs.weight"))
        weights = map_gguf_weights(tensors)
        model = cls(config)
        model._omit_shared_kv_parameters(weights)

        def quantization_for(name, module):
            if not isinstance(module, (nn.Embedding, nn.Linear)) or name == "ple.per_layer_model_projection":
                return False
            return {"mode": "affine", "group_size": 32, "bits": 8 if name == "embed_tokens" else 4}

        nn.quantize(model, class_predicate=quantization_for)
        GemmaWeightsLoader().validate_weights(model, weights, dtype_for=gguf_weight_dtype)
        model.load_weights(list(weights.items()), strict=True)
        return model, metadata

    def _omit_shared_kv_parameters(self, weights: Mapping[str, mx.array]) -> None:
        """共享层可省略整组投影和 K Norm，部分缺失由严格加载报错。"""
        for i in self._kv_sources:
            prefix = f"layers.{i}.self_attn."
            kv_prefixes = tuple(prefix + name for name in ("k_proj.", "v_proj.", "k_norm."))
            if not any(name.startswith(kv_prefixes) for name in weights):
                attention = self.layers[i].self_attn
                del attention.k_proj, attention.v_proj, attention.k_norm

    def __init__(self, config: Mapping[str, Any]):
        super().__init__()
        if not config.get("tie_word_embeddings", True):
            raise ValueError("Gemma 4 E2B requires tied word embeddings")

        layer_types = config["layer_types"]
        num_layers = config["num_hidden_layers"]
        num_shared = config["num_kv_shared_layers"]
        if num_layers <= 0 or len(layer_types) != num_layers or not 0 <= num_shared < num_layers:
            raise ValueError("Invalid decoder layer or shared K/V layer count")

        first_shared = num_layers - num_shared
        last_by_type = {mode: i for i, mode in enumerate(layer_types[:first_shared])}
        self._kv_sources = {}
        for i in range(first_shared, num_layers):
            mode = layer_types[i]
            if mode not in last_by_type:
                raise ValueError(f"No non-shared K/V source for attention type {mode}")
            self._kv_sources[i] = last_by_type[mode]
        self._kv_producers = set(self._kv_sources.values())

        hidden_size = config["hidden_size"]
        self.embed_tokens = Embedding(config["vocab_size"], hidden_size)
        self.ple = Gemma4PLE(config)
        self.layers = [Gemma4DecoderLayer(config, i) for i in range(num_layers)]
        self._cache_owner = object()
        self.norm = RMSNorm(hidden_size, config["rms_norm_eps"])
        self.embedding_scale = hidden_size**0.5
        self.final_logit_softcapping = config.get("final_logit_softcapping")
        if self.final_logit_softcapping is not None and self.final_logit_softcapping <= 0:
            raise ValueError("Final logit softcap must be positive")

    def make_cache(self) -> KVCache:
        """为一次新会话创建空缓存。共享消费者沿用来源层的 K/V。"""
        windows = {
            i: layer.self_attn.sliding_window
            for i, layer in enumerate(self.layers)
            if i not in self._kv_sources
        }
        return KVCache(windows, owner=self._cache_owner)

    def __call__(
        self,
        input_ids: mx.array,
        *,
        logits_to_keep: int = 0,
        offset: int | mx.array | None = None,
        cache: KVCache | None = None,
    ) -> mx.array:
        """执行一次前向。`logits_to_keep=1` 只投影最后一个 token 的 logits。

        传入 cache 后，只需提供新 token。绝对位置由缓存管理，
        缓存随本次 logits 求值成功提交。
        """
        if input_ids.ndim != 2 or not all(input_ids.shape):
            raise ValueError("Expected non-empty input IDs with shape [batch, tokens]")
        if not mx.issubdtype(input_ids.dtype, mx.integer):
            raise ValueError("Input IDs must have an integer dtype")
        if logits_to_keep < 0:
            raise ValueError("logits_to_keep must be non-negative")

        if cache is None:
            return self._forward(input_ids, logits_to_keep, 0 if offset is None else offset)
        if offset is not None:
            raise ValueError("Offset is managed automatically while using a KV cache")
        with cache._advance(self._cache_owner, *input_ids.shape) as (position, append):
            logits = self._forward(input_ids, logits_to_keep, position, append)
            mx.eval(logits)
        return logits

    def _forward(self, input_ids, logits_to_keep, offset, cache_append=None):
        hidden_states = self.embed_tokens(input_ids)
        hidden_states = hidden_states * mx.array(self.embedding_scale, dtype=hidden_states.dtype)
        per_layer_inputs = self.ple(input_ids, hidden_states)

        shared_kv = {}
        for i, layer in enumerate(self.layers):
            key_values = None
            if i in self._kv_sources:
                key_values = shared_kv[self._kv_sources[i]]
            elif cache_append is not None or i in self._kv_producers:
                key_values = layer.project_kv(hidden_states, offset=offset)
                if cache_append is not None:
                    key_values = cache_append(i, key_values)
                if i in self._kv_producers:
                    shared_kv[i] = key_values
            hidden_states = layer(
                hidden_states,
                per_layer_inputs[..., i, :],
                offset=offset,
                key_values=key_values,
            )

        hidden_states = self.norm(hidden_states)
        if logits_to_keep:
            hidden_states = hidden_states[:, -logits_to_keep:, :]
        logits = self.embed_tokens.as_linear(hidden_states)
        cap = self.final_logit_softcapping
        if cap is not None:
            logits = mx.tanh(logits / cap) * cap
        return logits
