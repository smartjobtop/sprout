"""python -m sprout.studio 75"""
import argparse
import json
from . import evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "lesson", nargs="?", type=int, choices=range(75, 155), metavar="75..154"
    )
    group.add_argument("--all", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    data = [evaluate(i) for i in (range(75, 155) if args.all else [args.lesson])]
    if args.json:
        print(json.dumps(data, ensure_ascii=False, allow_nan=False))
        return
    for item in data:
        print(item["n"], item["file"], item["code"], sep="\n")
        print("input  →  intermediate  →  result")
        for point in item["points"]:
            print("  →  ".join(f"{x:.8g}" for x in point))


if __name__ == "__main__":
    main()
