"""第 67、68、73 课。为了能交换权重，参数名称与 MiniMind 3 的 dense 配置对应。"""
from typing import NamedTuple
import torch
from torch import nn
from .layers import RMSNorm, Attention, SwiGLU

# (通道宽度, 前馈宽度, 层数)，头宽 32，每两个查询头共享一组 KV。
SIZES = {
    "base": (128, 448, 2),
    "1m": (192, 672, 2),
    "10m": (384, 1088, 6),
    "50m": (640, 1952, 10),
}


def count(size):
    d, f, depth = SIZES[size]
    return 64 * d + depth * (3 * d * d + 3 * d * f + 2 * d + 64) + d


class Block(nn.Module):
    def __init__(self, d, f):
        super().__init__()
        self.input_layernorm = RMSNorm(d)
        self.self_attn = Attention(d, d // 32, d // 64)
        self.post_attention_layernorm = RMSNorm(d)
        self.mlp = SwiGLU(d, f)

    def forward(self, x, cache):
        mix, new_cache = self.self_attn(self.input_layernorm(x), cache)
        x = x + mix
        return x + self.mlp(self.post_attention_layernorm(x)), new_cache


class Prediction(NamedTuple):
    logits: torch.Tensor
    loss: torch.Tensor | None
    cache: list


class SproutLM(nn.Module):
    def __init__(self, size="base"):
        super().__init__()
        d, f, depth = SIZES[size]
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(64, d)
        self.model.layers = nn.ModuleList(Block(d, f) for _ in range(depth))
        self.model.norm = RMSNorm(d)
        self.lm_head = nn.Linear(d, 64, bias=False)
        self.lm_head.weight = self.model.embed_tokens.weight
        for weight in self.parameters():
            if weight.ndim == 2:
                nn.init.normal_(weight, std=0.02)

    def forward(self, input_ids, labels=None, cache=None):
        layers = self.model.layers
        if cache is None:
            cache = [None] * len(layers)
        elif len(cache) != len(layers) or labels is not None:
            raise ValueError("缓存仅用于推理，每层一份")
        x = self.model.embed_tokens(input_ids)
        updated = []
        for layer, past in zip(layers, cache):
            x, present = layer(x, past)
            updated.append(present)
        logits = self.lm_head(self.model.norm(x))
        loss = None
        if labels is not None:
            if labels.shape != input_ids.shape or labels.size(1) < 2:
                raise ValueError("训练时需要等长的输入和标签，至少两个位置")
            pred = logits[:, :-1].reshape(-1, 64)
            target = labels[:, 1:].reshape(-1)
            loss = -pred.log_softmax(-1).gather(1, target[:, None]).mean()
        return Prediction(logits, loss, updated)
