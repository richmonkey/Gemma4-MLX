"""MLX 文本生成采样。"""

import math
from dataclasses import dataclass

import mlx.core as mx


@dataclass(frozen=True)
class SamplingConfig:
    """Temperature 为零时使用 Greedy，Top-K 为零时保留整个词表。"""

    temperature: float = 0.0
    top_k: int = 0
    top_p: float = 1.0

    def __post_init__(self):
        if not math.isfinite(self.temperature) or self.temperature < 0:
            raise ValueError("temperature must be finite and non-negative")
        if not isinstance(self.top_k, int) or self.top_k < 0:
            raise ValueError("top_k must be a non-negative integer")
        if not 0 < self.top_p <= 1:
            raise ValueError("top_p must be in (0, 1]")

    def sample(self, logits: mx.array, *, key: mx.array | None = None) -> mx.array:
        """从一维词表 logits 中选择一个 token ID。"""
        if logits.ndim != 1 or logits.size == 0:
            raise ValueError("Expected a non-empty one-dimensional logits array")
        if self.temperature == 0:
            return mx.argmax(logits)

        scores = logits.astype(mx.float32)
        scores = (scores - mx.max(scores)) / self.temperature
        indices = None
        if 0 < self.top_k < scores.size:
            indices = mx.argpartition(-scores, self.top_k - 1)[: self.top_k]
            scores = scores[indices]
        if self.top_p < 1:
            order = mx.argsort(-scores)
            scores = scores[order]
            indices = order if indices is None else indices[order]
            preceding_mass = mx.cumsum(mx.softmax(scores), inclusive=False)
            scores = mx.where(preceding_mass < self.top_p, scores, -math.inf)

        sampled = mx.random.categorical(scores, key=key)
        return sampled if indices is None else indices[sampled]
