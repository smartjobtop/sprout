"""量化与端侧推理 · synthetic examples. Return (intermediate, result)."""

import math
from . import lab


@lab(115, [2, 3, 4, 8])
def symmetric(x):
    m = 2 ** (x - 1) - 1
    return m, 1 / m


@lab(116, [-2, -0.6, 0, 0.6, 2])
def int4(x):
    m = max(-7, min(7, round(7 * x)))
    return m, m / 7


@lab(117, [1, 2, 4, 8, 16])
def outlier(x):
    m = x / 7
    return m, abs(round(0.4 / m) * m - 0.4)


@lab(118, [8, 16, 32, 64, 128])
def storage(x):
    m = 2 * math.ceil(1024 / x)
    return m, 512 + m


@lab(119, [64, 128, 256, 512])
def kv_cache(x):
    m = 2 * 4 * 64 * 2 * x
    return m, 8 * m / 2**20


@lab(120, [5, 10, 20, 40])
def bandwidth(x):
    m = 2 / x
    return m, 1 / m


@lab(121, [1, 2, 5, 10, 20])
def latency(x):
    m = (x - 1) * 20
    return m, 120 + m


@lab(122, [1, 2, 4, 8])
def batching(x):
    m = 20 + 5 * x
    return m, 1000 * x / m


@lab(123, [1, 2, 4, 8, 16])
def amdahl(x):
    m = 25 + 75 / x
    return m, 100 / m


@lab(124, [10, 20, 40, 80, 160])
def tail(x):
    times = sorted([10] * 9 + [x])
    m = math.ceil(0.95 * len(times))
    return m, times[m - 1]
