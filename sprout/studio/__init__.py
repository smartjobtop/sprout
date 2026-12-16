"""Reproducible numeric labs. No downloads, training or network calls."""
import inspect
import math
from importlib import import_module

MODULES = [
    "data",
    "alignment",
    "vision",
    "scale",
    "edge",
    "agents",
    "world",
    "delivery",
]
INTRO = (1, 2, 4, 5, 6, 7, 9, 10, 12, 13, 16, 17)
LESSONS = INTRO + tuple(range(75, 155))
LABS = {}


def lab(number, inputs):
    def register(fn):
        if number in LABS or inputs != sorted(set(inputs)):
            raise ValueError(number)
        LABS[number] = fn, inputs
        return fn

    return register


def evaluate(number):
    if number not in LESSONS:
        raise ValueError(number)
    module = "foundations" if number in INTRO else MODULES[(number - 75) // 10]
    import_module(f"{__name__}.{module}")
    fn, xs = LABS[number]
    points = []
    for x in xs:
        mid, result = fn(x)
        if not (math.isfinite(mid) and math.isfinite(result)):
            raise ArithmeticError((number, x))
        points.append([x, mid, result])
    code, line = inspect.getsourcelines(fn)
    return dict(
        n=number,
        file=module,
        line=line + 1,
        code="".join(code[1:]).strip(),
        points=points,
    )
