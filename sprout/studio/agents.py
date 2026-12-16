"""Agent 与检索 · synthetic examples. Return (intermediate, result)."""

import math
import itertools
from . import lab


@lab(125, [0, 1, 2, 3, 4])
def cosine(x):
    m = math.hypot(1, x)
    return m, 1 / m


@lab(126, [0, 1, 2, 3, 4])
def overlap(x):
    m = 6 - x
    return m, 1 + math.ceil((18 - 6) / m)


@lab(127, [1, 2, 3, 4, 5])
def recall(x):
    ranked = ["a", "b", "c", "d", "e"]
    truth = {"b", "d"}
    m = len(truth.intersection(ranked[:x]))
    return m, m / len(truth)


@lab(128, [1, 2, 3, 5, 10])
def fusion(x):
    m = 1 / (4 + x)
    return m, 1 / (4 + 3) + m


@lab(129, [0, 1, 2, 3, 4])
def evidence(x):
    m = 4 - x
    return m, (4 - m) / 4


@lab(130, [0, 1, 2, 3, 4])
def tool_gate(x):
    name, arg = [
        ("count", 2),
        ("send", 1),
        ("count", -1),
        ("count", True),
        ("count", 5),
    ][x]
    m = int(name == "count")
    return m, int(
        m and isinstance(arg, int) and not isinstance(arg, bool) and 0 <= arg <= 5
    )


@lab(131, [0, 2, 4, 5, 9])
def budget(x):
    costs = list(itertools.accumulate([2, 3, 4]))
    m = sum(c <= x for c in costs)
    return (costs[m] if m < 3 else costs[-1]), m


@lab(132, [0, 2, 4, 6, 8])
def memory(x):
    m = x / 2
    return m, 2 ** (-m)


@lab(133, [1, 2, 3, 5, 10])
def chain(x):
    m = 0.9
    return m, math.prod([m] * x)


@lab(134, [1, 2, 3, 4, 5, 6])
def trace(x):
    states = ["plan", "search", "read", "search", "read", "search"][:x]
    m = len(set(states))
    return m, x - m
