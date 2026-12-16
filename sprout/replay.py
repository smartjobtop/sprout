"""比较纯短答和长短混合训练。验证集选型，GPU 计时只用于描述开销。"""
import argparse
import json
import math
import time
from pathlib import Path

import torch

from . import experiment as exp, lab
from .tasks import examples, greedy, score

RATES = {"short": 0.005, "mixed": 0.005, "small": 0.002}
NAMES = ("base", *RATES)
ROUNDS = 25
WARMUP = 5


def sets(rows, abc, device):
    return (examples(rows, abc, device), examples(rows, abc, device, original=True))


def new_model(name, folder, device):
    if name == "base":
        return exp.reload_best(folder / "base", device)
    if name not in RATES:
        raise ValueError("未知实验路线")
    return lab.start("hard" if name == "small" else "lora", folder, device)


def reload(name, folder, device):
    model = new_model(name, folder, device)
    if name != "base":
        lab.restore(model, folder / (name + ".safetensors"))
    return model.eval()


def loss(model, data, idx):
    x, y = data
    return model(input_ids=x[idx], labels=y[idx]).loss


def fit(name, folder, device, data, dev, progress):
    model = new_model(name, folder, device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=RATES[name])
    rng = torch.Generator().manual_seed(exp.SEED)
    best = math.inf
    for step in range(1, 101):
        model.train()
        opt.zero_grad(set_to_none=True)
        idx = torch.randint(len(data[0][0]), (exp.BATCH,), generator=rng)
        if name == "short":
            objective = loss(model, data[0], idx)
        else:
            # 分开计算，两种回答各占一半，避免更长的回答获得更高权重。
            left, right = idx.chunk(2)
            objective = (loss(model, data[0], left) + loss(model, data[1], right)) / 2
        objective.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        validation = None
        if step % 10 == 0:
            model.eval()
            with torch.no_grad():
                validation = sum(loss(model, d, slice(None)).item() for d in dev) / 2
            if validation < best:
                lab.save(model, folder / (name + ".safetensors"))
                best = validation
        progress(name, step, RATES[name], objective.item(), validation)


@torch.inference_mode()
def benchmark(model, short):
    x, labels = short
    start = int((labels[0] != -100).nonzero()[0].item())
    prompt = x[:, :start]
    if len(prompt) != 16 or not prompt.is_cuda:
        raise ValueError("测速需要 16 条验证提示和一张 CUDA 卡")
    for _ in range(WARMUP):
        greedy(model, prompt, 3)
    torch.cuda.synchronize(prompt.device)
    times = []
    for _ in range(ROUNDS):
        begin = time.perf_counter_ns()
        greedy(model, prompt, 3)
        torch.cuda.synchronize(prompt.device)
        times.append((time.perf_counter_ns() - begin) / 1e6)
    return times


def run(folder, device, progress):
    rows, dev, abc, _ = exp.corpus()
    folder.mkdir(parents=True, exist_ok=False)
    exp.train(folder / "base", device, progress=progress)
    data, validation = sets(rows, abc, device), sets(dev, abc, device)
    for name in RATES:
        fit(name, folder, device, data, validation, progress)
    # 只测从文件重载过的权重，排除训练、加载和分词时间。
    times = {name: benchmark(reload(name, folder, device), validation[0]) for name in NAMES}
    lab.write(folder / "timing.json", times)


def metrics(model, data):
    return {k: score(model, batch) for k, batch in zip(("short", "long"), data)}


def verify(folder):
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    files = {"base/best.safetensors", "base/report.json", "curves.json", "results.json"}
    files.update(name + ".safetensors" for name in RATES)
    if set(manifest) != files or any(exp.digest(folder / f) != manifest[f] for f in files):
        raise ValueError("文件清单或摘要不符")
    report = json.loads((folder / "results.json").read_text(encoding="utf-8"))
    _, dev, abc, source = exp.corpus()
    if report["data_sha256"] != source or report["rates"] != RATES:
        raise ValueError("样本或配方不符")
    data = sets(dev, abc, "cpu")
    for name in NAMES:
        scores = metrics(reload(name, folder, "cpu"), data)
        for kind, values in scores.items():
            expected = report["validation"][name][kind]
            if not math.isclose(values["loss"], expected["loss"], abs_tol=1e-5, rel_tol=1e-4):
                raise ValueError("验证损失不符")
            if any(values[k] != expected[k] for k in ("count", "first", "exact", "ended")):
                raise ValueError("验证成绩不符")
        print(name, "短答", scores["short"]["exact"], "长答", scores["long"]["exact"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", type=Path, required=True, help="解压后的 replay 目录")
    args = parser.parse_args()
    torch.set_num_threads(2)
    verify(args.verify)


if __name__ == "__main__":
    main()
