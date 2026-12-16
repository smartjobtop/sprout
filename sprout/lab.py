"""python -m sprout.lab --out runs/lab 完成全部实验。"""

import argparse
import json
import math
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from .experiment import BATCH, SEED, corpus, digest, encode, reload_best, train
from .report import render
from .tasks import (
    ALPHA,
    RANK,
    STUDENT,
    TEMP,
    active,
    attach,
    examples,
    greedy,
    objective,
    score,
    student,
)
from .vision import evaluate_projection, fit_projection, projector

STAGES = {"sft": 0.0005, "lora": 0.005, "hard": 0.002, "kd": 0.002}
STEPS = 100


def write(path, obj):
    path.write_text(
        json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
    )


def save(model, path):
    # named_parameters 只遍历共享权重一次。LoRA 分支只写可训练矩阵。
    weights = {
        n: p.detach().cpu().contiguous()
        for n, p in model.named_parameters()
        if p.requires_grad
    }
    save_file(weights, str(path))


@torch.no_grad()
def restore(model, path):
    weights = load_file(str(path), device="cpu")
    params = {n: p for n, p in model.named_parameters() if p.requires_grad}
    if weights.keys() != params.keys():
        raise ValueError("检查点与可训练层不匹配")
    for name, p in params.items():
        tensor = weights[name]
        if (
            tensor.shape != p.shape
            or tensor.dtype != p.dtype
            or not torch.isfinite(tensor).all()
        ):
            raise ValueError("权重形状、类型或数值不正确")
        p.copy_(tensor)
    return model.eval()


def start(stage, folder, device):
    if stage in ("hard", "kd"):
        return student(device)
    model = reload_best(folder / "base", device)
    return attach(model) if stage == "lora" else model


def fit(stage, folder, device, data, dev, teacher=None, *, progress=None):
    model = start(stage, folder, device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=STAGES[stage])
    gen = torch.Generator().manual_seed(SEED)
    x, y = data
    best = math.inf
    path = folder / (stage + ".safetensors")
    if teacher is not None:
        teacher.eval().requires_grad_(False)
    with (folder / (stage + ".jsonl")).open("x", encoding="utf-8") as log:
        for step in range(1, STEPS + 1):
            model.train()
            idx = torch.randint(len(x), (BATCH,), generator=gen)
            logits, target = active(model(input_ids=x[idx]).logits, y[idx])
            soft = None
            if teacher is not None:
                with torch.no_grad():
                    soft, _ = active(teacher(input_ids=x[idx]).logits, y[idx])
            loss = objective(logits, target, soft)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            opt.step()
            row = {"step": step, "train_objective": loss.item()}
            if step % 10 == 0:
                model.eval()
                with torch.no_grad():
                    val = model(input_ids=dev[0], labels=dev[1]).loss.item()
                row["dev_ce"] = val
                if val < best:
                    best = val
                    best_step = step
                    save(model, path)
            if progress is not None:
                progress(
                    stage,
                    step,
                    STAGES[stage],
                    row["train_objective"],
                    row.get("dev_ce"),
                )
            print(json.dumps(row, allow_nan=False), file=log)
    model = restore(start(stage, folder, device), path)
    stats = score(model, dev)
    if not math.isclose(stats["loss"], best, rel_tol=1e-4, abs_tol=1e-5):
        raise RuntimeError("重载验证不一致")
    return model, dict(
        **stats,
        step=best_step,
        lr=STAGES[stage],
        trained=sum(p.numel() for p in params),
        bytes=path.stat().st_size,
    )


def pairs(rows, abc):
    mapping = sorted({(abc.index(r[1]) + 3, abc.index(r[9]) + 3) for r in rows})
    return tuple(zip(*mapping))


def run(folder, device, *, progress=None):
    """可选 progress(phase, step, lr, loss, dev_loss) 在每次更新后执行，step 从每阶段的 1 开始。"""
    rows, dev, abc, data_hash = corpus()
    folder.mkdir(parents=True, exist_ok=False)
    base = train(folder / "base", device, progress=progress)
    model = reload_best(folder / "base", device)
    data = examples(rows, abc, device)
    validation = examples(dev, abc, device)
    report = {
        "version": 1,
        "student": STUDENT,
        "torch_version": str(torch.__version__),
        "device": device,
        "seed": SEED,
        "steps": STEPS,
        "batch": BATCH,
        "data_sha256": data_hash,
        "rank": RANK,
        "alpha": ALPHA,
        "temperature": TEMP,
        "base_original": score(model, examples(dev, abc, device, original=True)),
        "base_prompt": score(model, validation),
        "base_step": base["best_step"],
        "runs": {},
    }
    teacher = None
    for stage in STAGES:
        current, stats = fit(
            stage,
            folder,
            device,
            data,
            validation,
            teacher if stage == "kd" else None,
            progress=progress,
        )
        if stage == "sft":
            teacher = current
        report["runs"][stage] = stats
        print(stage, stats)
    animals, sounds = pairs(rows, abc)
    head = fit_projection(model, animals, device, progress=progress)
    save(head, folder / "visual.safetensors")
    report["visual"] = evaluate_projection(model, head, animals, sounds, abc, device)
    print("visual", report["visual"])
    write(folder / "results.json", report)
    render(folder, report)
    files = [p for p in folder.rglob("*") if p.is_file()]
    write(
        folder / "manifest.json",
        {p.relative_to(folder).as_posix(): digest(p) for p in sorted(files)},
    )
    verify(folder, device)
    return report


def verify(folder, device):
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    files = {
        "base/best.safetensors",
        "base/report.json",
        "base/curve.jsonl",
        "results.json",
        "report.html",
        "visual.safetensors",
    }
    files.update(name + ext for name in STAGES for ext in (".jsonl", ".safetensors"))
    if set(manifest) != files:
        raise ValueError("文件清单不完整或包含未知路径")
    for name in sorted(files):
        path = folder / name
        if not path.is_file() or digest(path) != manifest[name]:
            raise ValueError("文件摘要不匹配 " + name)
    report = json.loads((folder / "results.json").read_text(encoding="utf-8"))
    rows, dev, abc, data_hash = corpus()
    if report["data_sha256"] != data_hash:
        raise ValueError("数据版本不匹配")
    validation = examples(dev, abc, device)
    base = reload_best(folder / "base", device)

    def compare(stats, expected):
        if not math.isclose(
            expected["loss"], stats["loss"], rel_tol=1e-4, abs_tol=1e-5
        ) or any(stats[k] != expected[k] for k in ("first", "exact", "ended", "count")):
            raise ValueError("重载后成绩不一致")

    compare(score(base, validation), report["base_prompt"])
    compare(
        score(base, examples(dev, abc, device, original=True)), report["base_original"]
    )
    for stage in STAGES:
        model = restore(start(stage, folder, device), folder / (stage + ".safetensors"))
        compare(score(model, validation), report["runs"][stage])
    head = restore(projector(device), folder / "visual.safetensors")
    if (
        evaluate_projection(base, head, *pairs(rows, abc), abc, device)
        != report["visual"]
    ):
        raise ValueError("视觉对照结果不一致")
    print("文件摘要与重载复评一致", folder)


def ask(folder, device, prompt):
    _, _, abc, _ = corpus()
    if not 1 <= len(prompt) <= 60 or set(prompt) - set(abc):
        raise ValueError("请输入 1 至 60 个训练字表内的字符")
    ids = torch.tensor([encode(prompt, abc)], device=device)
    vocab = ["<pad>", "<bos>", "<eos>", *abc]
    for name in ("base", *STAGES):
        model = (
            reload_best(folder / "base", device)
            if name == "base"
            else restore(start(name, folder, device), folder / (name + ".safetensors"))
        )
        output = greedy(model, ids, 3)[0].tolist()
        print(
            name,
            "".join(vocab[t] if t < len(vocab) else f"<{t}>" for t in output if t != 0),
        )


def main():
    parser = argparse.ArgumentParser(description="新芽进阶实验 · 仅使用随库合成数据")
    parser.add_argument("--out", type=Path, default=Path("runs/lab"))
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--verify", action="store_true", help="仅校验与重载，禁止训练")
    parser.add_argument(
        "--ask", metavar="短答提示", help="校验后并排生成三个词元，例 森林，小猫发出"
    )
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA 不可用")
    torch.set_num_threads(2)
    try:
        if args.verify or args.ask is not None:
            verify(args.out, args.device)
            if args.ask is not None:
                ask(args.out, args.device, args.ask)
        else:
            run(args.out, args.device)
    except (ValueError, OSError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
