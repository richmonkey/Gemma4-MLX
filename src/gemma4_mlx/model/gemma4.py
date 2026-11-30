"""Gemma 4 E2B-it 文本模型的完整前向计算。"""

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn

from .decoder import Gemma4DecoderLayer
from .layers import Embedding, RMSNorm
from .ple import Gemma4PLE
from ..weights import GemmaWeightsLoader


class Gemma4Model(nn.Module):
    """用 checkpoint 的 text_config 构造文本模型。

    输入形状为 [batch, tokens]，默认返回 [batch, tokens, vocab_size]。
    输出头通过 `embed_tokens.as_linear` 使用同一张词嵌入表。
    同一次前向中，共享层复用同类型最后一个非共享层的 K/V。
    """

    @classmethod
    def from_pretrained(cls, model_path: str | Path) -> "Gemma4Model":
        """从本地目录加载配置和 BF16 权重，也可直接传入权重文件或索引。"""
        path = Path(model_path)
        loader = GemmaWeightsLoader()
        weights = loader.map_weights(loader.load(path))
        directory = path if path.is_dir() else path.parent
        config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        model = cls(config.get("text_config", config))
        loader.validate_weights(model, weights)
        model.load_weights(list(weights.items()), strict=True)
        return model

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
        self.norm = RMSNorm(hidden_size, config["rms_norm_eps"])
        self.embedding_scale = hidden_size**0.5
        self.final_logit_softcapping = config.get("final_logit_softcapping")
        if self.final_logit_softcapping is not None and self.final_logit_softcapping <= 0:
            raise ValueError("Final logit softcap must be positive")

    def __call__(
        self,
        input_ids: mx.array,
        *,
        logits_to_keep: int = 0,
        offset: int | mx.array = 0,
    ) -> mx.array:
        """执行一次前向。`logits_to_keep=1` 只投影最后一个 token 的 logits。"""
        if input_ids.ndim != 2 or not all(input_ids.shape):
            raise ValueError("Expected non-empty input IDs with shape [batch, tokens]")
        if not mx.issubdtype(input_ids.dtype, mx.integer):
            raise ValueError("Input IDs must have an integer dtype")
        if logits_to_keep < 0:
            raise ValueError("logits_to_keep must be non-negative")

        hidden_states = self.embed_tokens(input_ids)
        hidden_states = hidden_states * mx.array(self.embedding_scale, dtype=hidden_states.dtype)
        per_layer_inputs = self.ple(input_ids, hidden_states)

        shared_kv = {}
        for i, layer in enumerate(self.layers):
            if i in self._kv_producers:
                shared_kv[i] = layer.project_kv(hidden_states, offset=offset)
            source = self._kv_sources.get(i, i)
            hidden_states = layer(
                hidden_states,
                per_layer_inputs[..., i, :],
                offset=offset,
                key_values=shared_kv.get(source),
            )

        hidden_states = self.norm(hidden_states)
        if logits_to_keep:
            hidden_states = hidden_states[:, -logits_to_keep:, :]
        logits = self.embed_tokens.as_linear(hidden_states)
        cap = self.final_logit_softcapping
        if cap is not None:
            logits = mx.tanh(logits / cap) * cap
        return logits
