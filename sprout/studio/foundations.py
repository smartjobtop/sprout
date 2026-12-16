"""Small, deterministic checks of introductory examples."""
from . import lab


@lab(1, [1, 2, 3, 4])
def intent(x):
    requests = [("请停一下", 1), ("停字怎么读", 0), ("不要停", 0), ("先暂停", 1)]
    m = sum(flag for _, flag in requests[:x])
    return m, x - m


@lab(2, [1, 2, 3, 4])
def baseline(x):
    rows = [("停一下", 1), ("别停", 0), ("停是什么意思", 0), ("继续", 0)]
    hits = [label for text, label in rows[:x] if "停" in text]
    return len(hits), hits.count(0)


@lab(4, [60, 70, 80, 90])
def threshold(x):
    m = int(80 >= x)
    return m, int(m and 100 >= 95)


@lab(5, [1, 2, 3, 4, 5])
def schema(x):
    keys = ["id", "group", "split", "text", "label"]
    m = len(set(keys) - set(keys[:x]))
    return m, int(m == 0)


@lab(6, [1, 2, 3, 4])
def leakage(x):
    train = {"a", "b"}
    dev = set("cadf"[:x])
    m = len(dev.intersection(train))
    return m, len(dev - train)


@lab(7, [1, 2, 3, 4])
def review(x):
    m = abs(x - 3)
    return m, int(m == 0)


@lab(9, [0, 25, 50, 75, 100])
def distill(x):
    m = 0.7 * x / 100
    return m, m + 1 - x / 100


@lab(10, [1, 2, 3, 4])
def workflow(x):
    m = int(x == 4)
    return m, int(m and 0.8 >= 0.9)


@lab(12, [0, 1, 2, 4])
def feedback(x):
    m = 8 + x
    return m, 8 / m


@lab(13, [1, 2, 3, 4])
def tokens(x):
    m = len(["开始", *("小猫看书"[:x]), "结束"])
    return m, m - 1


@lab(16, [0, 1, 2, 3, 4])
def acceptance(x):
    required = ["goal", "baseline", "report", "limits"]
    m = len(required[x:])
    return m, int(m == 0)


@lab(17, [0, 1, 2, 3])
def clarify(x):
    m = int(x > 0)
    return m, 1 - m
