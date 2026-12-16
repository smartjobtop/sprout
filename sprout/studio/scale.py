"""专家与分布式训练 · synthetic examples. Return (intermediate, result)."""

import math
from . import lab


@lab(105, [2, 4, 8, 16])
def active(x):
    m = 2 + 2 * x
    return m, 2 + 2 * min(2, x)


@lab(106, [-2, -1, 0, 1, 2])
def routing(x):
    scores = [x, 0]
    m = scores.index(max(scores))
    return m, math.exp(scores[m]) / sum(math.exp(v) for v in scores)


@lab(107, [1, 2, 3, 4, 5])
def capacity(x):
    m = sum(min(x, n) for n in [4, 2])
    return m, 6 - m


@lab(108, [0, 2, 4, 6, 8])
def balance(x):
    m = x / 8
    return m, (2 * m - 1) ** 2


@lab(109, [1, 2, 4, 8, 16])
def causal(x):
    m = x
    return m, sum(range(1, m + 1))


@lab(110, [1, 2, 3, 4, 8])
def window(x):
    m = 8 - x
    return m, sum(min(i, x) for i in range(1, 9))


@lab(111, [0, 1, 2, 3, 4])
def rotary(x):
    m = 45 * x
    return m, math.cos(math.radians(m))


@lab(112, [1, 2, 4, 8])
def zero(x):
    m = 12 / x
    return m, 4 + m


@lab(113, [1, 2, 4, 8])
def allreduce(x):
    m = 64 / x
    return m, 2 * (x - 1) * m


@lab(114, [1, 2, 3, 6, 12])
def pipeline(x):
    m = x + 4 - 1
    return m, x / m
