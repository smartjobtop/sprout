"""第 57–58 课。小语料的字符级 BPE，演示合并顺序，遇到未知字就明确报错。"""
from collections import Counter


def merge(seq, pair, new_id):
    out, i = [], 0
    while i < len(seq):
        if tuple(seq[i : i + 2]) == pair:
            out.append(new_id)
            i += 2
        else:
            out.append(seq[i])
            i += 1
    return out


class Tokenizer:
    def __init__(self, train, rounds=0):
        train = list(train)
        self.symbols = sorted(set("".join(train)))
        self.ids = {ch: i + 3 for i, ch in enumerate(self.symbols)}
        self.rules = []
        rows = [self.encode(s) for s in train]
        for _ in range(rounds):
            counts = Counter(p for row in rows for p in zip(row, row[1:]))
            if not counts or max(counts.values()) < 2:
                break
            pair = min(counts, key=lambda p: (-counts[p], p))
            new_id = len(self.symbols) + 3
            self.symbols.append("".join(self.symbols[i - 3] for i in pair))
            self.rules.append((pair, new_id))
            rows = [merge(row, pair, new_id) for row in rows]

    def encode(self, text):
        row = [self.ids[ch] for ch in text]
        for pair, new_id in self.rules:
            row = merge(row, pair, new_id)
        return row

    def decode(self, row):
        if any(i < 3 or i >= len(self.symbols) + 3 for i in row):
            raise ValueError("仅接受正文编号")
        return "".join(self.symbols[i - 3] for i in row)
