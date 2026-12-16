"""企业定制与交付 · synthetic examples. Return (intermediate, result)."""

import math
from . import lab


@lab(145, [0, 20, 50, 100])
def scope(x):
    m = x * 0.6
    return m, m * 2


@lab(146, [1, 2, 3, 4, 5])
def consent(x):
    rows = [(9, 0, 1), (12, 1, 1), (6, 1, 0), (8, 1, 1), (5, 0, 0)]
    ok = [n for n, a, r in rows[:x] if a and r]
    return len(ok), sum(ok)


@lab(147, [0, 2, 5, 8, 12])
def coverage(x):
    groups = [12, 7, 6, x]
    return min(groups), sum(max(0, 8 - n) for n in groups)


@lab(148, [0, 2, 5, 8, 10])
def agreement(x):
    m = x / 10
    return m, (m - 0.5) / 0.5


@lab(149, [0, 1, 2, 3, 4])
def risk(x):
    m = x * 8
    return m, m + 8 - x


@lab(150, [0, 5, 8, 9, 10])
def wilson(x):
    m = x / 10
    z = 1.96
    k = z * z / 10
    return m, (m + k / 2 - z * math.sqrt((m * (1 - m) + k / 4) / 10)) / (1 + k)


@lab(151, [70, 80, 85, 90, 95])
def shortlist(x):
    rows = [(1, 78, 2, 30, 1), (2, 88, 9, 45, 2), (4, 88, 4, 60, 3), (8, 92, 6, 80, 4)]
    ok = [s for s, a, v, t, c in rows if a >= x and v <= 6 and t <= 80 and c <= 4]
    return len(ok), min(ok, default=0)


@lab(152, [0, 10, 20, 30, 40])
def break_even(x):
    m = 60 + 2 * x
    return m, 5 * x - m


@lab(153, [0, 1, 2, 3, 4, 5])
def release_gate(x):
    required = ["data", "model", "eval", "device", "rollback"]
    missing = set(required) - set(required[:x])
    return len(missing), int(not missing)


@lab(154, [0, 1, 2, 3, 5])
def monitor(x):
    m = x / 20
    return m, int(m > 0.1)
