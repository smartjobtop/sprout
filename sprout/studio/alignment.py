"""偏好对齐与强化学习 · synthetic examples. Return (intermediate, result)."""

import math
import statistics
from . import lab


@lab(85, [1, 2, 3, 4])
def masked_sft(x):
    losses = [9, 8, 1, 2, 3, 4]
    targets = losses[2 : 2 + x]
    m = len(targets)
    return m, sum(targets) / m


@lab(86, [0.1, 0.25, 0.5, 1])
def seq_logp(x):
    m = 0.5 * x
    return m, math.log(0.5) + math.log(x)


@lab(87, [-1, 0, 1, 2, 3])
def reward_pair(x):
    m = x - 1
    return m, 1 / (1 + math.exp(-m))


@lab(88, [-3, -1, 1, 3, 5])
def dpo(x):
    m = x - 1
    return m, math.log1p(math.exp(-0.5 * m))


@lab(89, [0.1, 0.25, 0.5, 0.75, 0.9])
def kl_penalty(x):
    m = sum(p * math.log(p / 0.5) for p in (x, 1 - x))
    return m, 1 - 0.5 * m


@lab(90, [0, 0.25, 0.5, 0.75, 1])
def discount(x):
    m = 0 + x * 4
    return m, 1 + x * m


@lab(91, [0.5, 0.8, 1, 1.2, 1.5])
def ppo(x):
    m = max(0.8, min(1.2, x))
    return m, min(x * 2, m * 2)


@lab(92, [0, 1, 2, 3, 4])
def grpo(x):
    r = [0, 2, x]
    m = statistics.mean(r)
    return m, (x - m) / statistics.pstdev(r)


@lab(93, [0, 0.25, 0.5, 0.75, 1])
def entropy(x):
    m = 1 - x
    return m, -sum(p * math.log2(p) for p in [x, m] if p)


@lab(94, [0, 1, 2, 3, 4])
def reward_hack(x):
    m = x * 1 + 0
    return m, 2 - m
