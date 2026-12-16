"""第 55、56、59、60 课。可在 CPU 上逐行核对，不需要模型权重。"""
import torch
from torch import nn


def slope(w=1.0):
    weight = torch.tensor(float(w), requires_grad=True)
    error = 2 * weight - 6
    loss = error.square() / 2
    loss.backward()
    return loss.item(), weight.grad.item()


class Linear(nn.Module):
    def __init__(self, inputs, outputs):
        super().__init__()
        self.W = nn.Parameter(torch.randn(inputs, outputs) * 0.02)
        self.b = nn.Parameter(torch.zeros(outputs))

    def forward(self, x):
        return x @ self.W + self.b


class TinyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden = Linear(2, 3)
        self.output = Linear(3, 1)

    def forward(self, x):
        return self.output(self.hidden(x).clamp_min(0))


def lookup(table, ids):
    return table[ids]


def bigram(rows, vocab):
    # 每行一个前字，每列一个后字。每格先放 1 做加一平滑。
    counts = torch.ones(vocab, vocab)
    for row in rows:
        for a, b in zip(row, row[1:]):
            counts[a, b] += 1
    return counts / counts.sum(dim=1, keepdim=True)
