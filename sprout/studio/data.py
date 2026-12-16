"""预训练与数据工程 · synthetic examples. Return (intermediate, result)."""

import math
import json
from . import lab


@lab(75, [1, 2, 4, 8])
def batch_tokens(x):
    m = 2 * 4 * x
    return m, m * (256 - 64)


@lab(76, [1, 2, 3, 4, 5])
def dedup(x):
    rows = ["Tea", " tea ", "Milk", "TEA", "Mint"]
    m = len({s.strip().casefold() for s in rows[:x]})
    return m, x - m


@lab(77, [0, 1, 2, 3, 4])
def jaccard(x):
    a = set(range(4))
    b = set(range(4 - x, 8 - x))
    m = len(a.union(b))
    return m, len(a.intersection(b)) / m


@lab(78, [1, 2, 3, 4, 5])
def source_split(x):
    groups = "ABABCC"
    m = set(groups[:x])
    return len(m), len(m.intersection(groups[x:]))


@lab(79, [4, 5, 6, 8, 10])
def packing(x):
    m = math.ceil(14 / x)
    return m, m * x - 14


@lab(80, [0.5, 1, 2, 4])
def mixture(x):
    m = 9 ** (1 / x)
    return m, 1 / (1 + m)


@lab(81, [998, 999, 1000, 1001, 1002])
def stable_ce(x):
    peak = max(x, 1000)
    m = math.exp(x - peak) + math.exp(1000 - peak)
    return m, math.log(m) + (peak - x)


@lab(82, [0, 1, 2, 5, 8])
def clip_norm(x):
    m = min(1, x / math.hypot(3, 4))
    return m, 3 * m


@lab(83, [0, 1, 2, 4, 6, 8])
def schedule(x):
    m = max(0, (x - 2) / 6)
    return m, min(1, x / 2) * (1 + math.cos(math.pi * m)) / 2


@lab(84, [0, 1, 2, 3, 4])
def resume(x):
    order = [7, 3, 9, 2, 10]
    state = json.loads(json.dumps(dict(order=order, cursor=x)))
    todo = state["order"][state["cursor"] :]
    return todo[0], sum(todo)
