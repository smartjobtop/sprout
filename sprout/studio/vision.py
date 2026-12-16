"""手写视觉语言模型 · synthetic examples. Return (intermediate, result)."""

import math
from . import lab


@lab(95, [1, 2, 4, 8, 16])
def patches(x):
    m = 16 // x
    return m, m * m


@lab(96, [0, 51, 102, 153, 255])
def pixel_mean(x):
    m = sum([0, 0, 255, x])
    return m, m / (4 * 255)


@lab(97, [0, 0.25, 0.5, 0.75, 1])
def projection(x):
    m = x - 0.5
    return m, 2 * m


@lab(98, [0, 1, 3, 4, 6, 11])
def coordinates(x):
    m, c = divmod(x, 4)
    return m, c


@lab(99, [-2, -1, 0, 1, 2])
def vision_attention(x):
    m = 1 / (1 + math.exp(-x))
    return m, 0.8 * m + 0.2 * (1 - m)


@lab(100, [8, 16, 32, 64])
def bridge(x):
    m = x * 128
    return m, m + 128


@lab(101, [1, 4, 8, 12, 16])
def prefix(x):
    m = x + 4
    return m, 24 - m


@lab(102, [1, 2, 4, 8])
def shift(x):
    m = x + 3
    return m, m - 1


@lab(103, [0.25, 0.5, 1, 2])
def contrast(x):
    m = (0.8 - (-0.2)) / x
    return m, math.log1p(math.exp(-m))


@lab(104, [0, 2, 4, 6, 8, 10])
def ablation(x):
    m = 8 - x
    return m, 100 * m / 10
