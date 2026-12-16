"""第 61–66 课。张量次序为 批次、头、时间、头宽。"""
import math
import torch
from torch import nn


def attend(q, k, v):
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.size(-1))
    # 已有缓存时，最后一行仍应看到所有键。查询的起点要加上缓存长度。
    rows, cols = scores.shape[-2:]
    future = torch.ones(rows, cols, device=q.device, dtype=torch.bool).triu(
        cols - rows + 1
    )
    weights = scores.masked_fill(future, -torch.inf).softmax(dim=-1)
    return weights @ v


def rotate(x, start=0):
    # 把末维前后两半视为一组组 (横坐标, 纵坐标)。
    half = x.size(-1) // 2
    positions = torch.arange(start, start + x.size(-2), device=x.device)
    rates = 1 / (1_000_000 ** (torch.arange(half, device=x.device).float() / half))
    angle = positions[:, None] * rates
    c, s = angle.cos(), angle.sin()
    a, b = x.chunk(2, dim=-1)
    return torch.cat([a * c - b * s, a * s + b * c], dim=-1)


class RMSNorm(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))

    def forward(self, x):
        mean_square = x.square().mean(dim=-1, keepdim=True)
        return self.weight * x * torch.rsqrt(mean_square + 1e-6)


class Attention(nn.Module):
    def __init__(self, d, heads, kv):
        super().__init__()
        if not 0 < kv <= heads or heads % kv or d % (2 * heads):
            raise ValueError("查询头须均分给 KV 头，每头宽度须为偶数")
        self.head_dim = h = d // heads
        self.copies = heads // kv
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, kv * h, bias=False)
        self.v_proj = nn.Linear(d, kv * h, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)
        self.q_norm = RMSNorm(h)
        self.k_norm = RMSNorm(h)

    def forward(self, x, cache=None):
        batch, steps, width = x.shape

        def project(layer):
            return layer(x).view(batch, steps, -1, self.head_dim).transpose(1, 2)

        start = 0 if cache is None else cache[0].size(2)
        q = rotate(self.q_norm(project(self.q_proj)), start)
        k = rotate(self.k_norm(project(self.k_proj)), start)
        v = project(self.v_proj)
        if cache is not None:
            k = torch.cat([cache[0], k], dim=2)
            v = torch.cat([cache[1], v], dim=2)
        # 只在计算时展开，缓存保留紧凑的 KV 头。
        y = attend(
            q, k.repeat_interleave(self.copies, 1), v.repeat_interleave(self.copies, 1)
        )
        return self.o_proj(y.transpose(1, 2).reshape(batch, steps, width)), (k, v)


class SwiGLU(nn.Module):
    def __init__(self, d, f):
        super().__init__()
        self.gate_proj = nn.Linear(d, f, bias=False)
        self.up_proj = nn.Linear(d, f, bias=False)
        self.down_proj = nn.Linear(f, d, bias=False)

    def forward(self, x):
        gate = self.gate_proj(x)
        return self.down_proj((gate * gate.sigmoid()) * self.up_proj(x))
