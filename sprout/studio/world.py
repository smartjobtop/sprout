"""世界模型与具身智能 · synthetic examples. Return (intermediate, result)."""

import statistics
from . import lab


@lab(135, [0, 1, 2, 3, 4])
def transition(x):
    m = sum(3 for _ in range(x))
    return m, 2 + m


@lab(136, [-2, 0, 2, 4, 6])
def velocity(x):
    m = x - 2
    return m, m / 0.5


@lab(137, [0, 1, 2, 3, 4, 5])
def latent(x):
    m = x // 2
    return m, (x - 2 * m) ** 2


@lab(138, [0, 1, 2, 3, 4])
def mse(x):
    m = sum(e**2 for e in [1, -1, 0, x])
    return m, m / 4


@lab(139, [0, 1, 2, 5, 10])
def rollout(x):
    m = 1.1**x
    return m, m - 1


@lab(140, [0, 1, 2, 3, 4])
def uncertainty(x):
    pred = [1, 3, x]
    m = statistics.mean(pred)
    return m, statistics.pvariance(pred)


@lab(141, [0, 1, 2, 3, 4])
def imitation(x):
    m = 4 - x
    return m, x / (x + m)


@lab(142, [-2, -1, 0, 1, 2])
def mpc(x):
    m = 1 + x
    return m, (3 - m) ** 2 + 0.25 * x * x


@lab(143, [0.5, 0.75, 1, 1.25, 1.5])
def domain(x):
    m = x * 2
    return m, abs(2 - m)


@lab(144, [0, 0.5, 1, 1.5, 2])
def episodes(x):
    errors = [0, 0.5, 1, 1.5, 2]
    m = sum(e <= x for e in errors)
    return m, m / len(errors)
