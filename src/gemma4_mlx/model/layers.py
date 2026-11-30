"""Gemma 4 文本模型的基础层。

Linear、Embedding 和标准 RoPE 直接使用 MLX 的实现。文本模型的无偏置
投影用 `Linear(input_dims, output_dims, bias=False)`。Embedding 的权重布局
为 [词表大小, 嵌入维度]，可用 `as_linear` 复用权重做输出投影。

两种 RoPE 的输入布局为 [批次, ..., 序列长度, 每头维度]，默认使用分半配对。
构造时从 checkpoint 配置读取维度和 rope_theta，解码时传入序列位置 offset。
"""

import math

import mlx.core as mx
import mlx.nn as nn
from mlx.nn import Embedding, Linear, RoPE

__all__ = ["Linear", "Embedding", "RMSNorm", "RoPE", "PartialRoPE", "gelu_tanh"]


def gelu_tanh(x: mx.array) -> mx.array:
    """用 FP32 计算 tanh 近似的 GELU，再转换回输入类型。"""
    return nn.gelu_approx(x.astype(mx.float32)).astype(x.dtype)


class RMSNorm(nn.Module):
    """沿最后一维归一化。with_scale=False 时没有权重参数。

    直接使用 checkpoint 的缩放权重。均方以 float32 累积，
    输出转换为输入的数据类型。
    """

    def __init__(self, dims: int, eps: float = 1e-6, *, with_scale: bool = True):
        super().__init__()
        self.eps = eps
        if with_scale:
            self.weight = mx.ones((dims,))

    def __call__(self, x: mx.array) -> mx.array:
        return mx.fast.rms_norm(x, self.get("weight"), self.eps).astype(x.dtype)


class PartialRoPE(nn.Module):
    """Gemma 4 的部分旋转编码，频率分母和配对跨度均由完整 head 决定。

    例如 dims=8、partial_rotary_factor=0.5 时，旋转 (0, 4) 和 (1, 5)，
    其余两对的旋转角为零。
    """

    def __init__(self, dims: int, partial_rotary_factor: float, *, base: float):
        super().__init__()
        if dims <= 0 or dims % 2:
            raise ValueError("RoPE head dimension must be positive and even")
        if not 0 <= partial_rotary_factor <= 1:
            raise ValueError("partial_rotary_factor must be between 0 and 1")
        if not math.isfinite(base) or base <= 0:
            raise ValueError("RoPE base must be finite and positive")

        self.dims = dims
        rotated_pairs = int(partial_rotary_factor * (dims // 2))
        pairs = mx.arange(dims // 2, dtype=mx.float32)
        wavelengths = mx.power(base, 2 * pairs / dims)
        # MLX divides position by freqs. An infinite wavelength gives zero rotation.
        self._wavelengths = mx.where(pairs < rotated_pairs, wavelengths, math.inf)

    def __call__(self, x: mx.array, offset: int | mx.array = 0) -> mx.array:
        if x.shape[-1] != self.dims:
            raise ValueError(f"Expected a head dimension of {self.dims}, got {x.shape[-1]}")
        return mx.fast.rope(
            x,
            self.dims,
            traditional=False,
            base=None,
            scale=1.0,
            offset=offset,
            freqs=self._wavelengths,
        )
