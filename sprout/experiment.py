"""从一批句子到一个可以重新载入的检查点。无需下载模型。"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from .model_minimind import MiniMindConfig, MiniMindForCausalLM

SEED = 39
BATCH = 16
CONFIG = {
    "hidden_size": 128,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "vocab_size": 64,
    "max_position_embeddings": 64,
    "use_moe": False,
    "flash_attn": False,
}
SAMPLES = Path(__file__).with_name("samples.json")
PREFIX = "小猫来到森林，发出"


def corpus():
    """仅从训练集建立字表。固定长度样本不需要补齐。"""
    raw = SAMPLES.read_bytes()
    data = json.loads(raw)
    train, dev = data["train"], data["dev"]
    rows = train + dev
    alphabet = "".join(sorted(set("".join(train))))
    if (
        (len(train), len(dev)) != (96, 16)
        or len(set(rows)) != len(rows)
        or any(
            len(row) != 13
            or row[0] != "小"
            or row[2:4] != "来到"
            or row[6:9] != "，发出"
            or row[9] != row[10]
            or row[-2:] != "声。"
            for row in rows
        )
        or len({row[1] for row in train}) != 8
        or len({row[1:6] for row in rows}) != len(rows)
        or len({(row[1], row[9]) for row in rows}) != 8
        or len({row[9] for row in rows}) != 8
        or len({row[4:6] for row in rows}) != 16
        or any(
            set(Counter(row[1] for row in split).values()) != {expected}
            for split, expected in [(train, 12), (dev, 2)]
        )
        or any(
            set(Counter(row[4:6] for row in split).values()) != {expected}
            for split, expected in [(train, 6), (dev, 1)]
        )
        or len(alphabet) + 3 > CONFIG["vocab_size"]
        or set("".join(dev)) - set(alphabet)
    ):
        raise ValueError("样本不符合本课的固定句式、词表或集合约定")
    return train, dev, alphabet, hashlib.sha256(raw).hexdigest()


def encode(text, alphabet):
    # 0 预留，1 表示开头，2 表示结尾。推理时必须让前缀保持开放。
    return [1] + [alphabet.index(ch) + 3 for ch in text]


def batch_ids(rows, alphabet, device):
    return torch.tensor(
        [encode(row, alphabet) + [2] for row in rows], dtype=torch.long, device=device
    )


def initialize():
    torch.manual_seed(SEED)
    return MiniMindForCausalLM(MiniMindConfig(**CONFIG))


def learning_rate(step, peak):
    return peak * min(step / 10, 1.0)


@torch.inference_mode()
def measure(model, ids):
    model.eval()
    out = model(input_ids=ids, labels=ids)
    # 第 9 列为“出”，该位置的输出预测第 10 列第一个叫声字。
    hits = (out.logits[:, 9].argmax(dim=-1) == ids[:, 10]).sum().item()
    return {"loss": out.loss.item(), "hits": hits, "count": len(ids)}


@torch.inference_mode()
def predict(model, alphabet, text):
    """只输入可见前缀。保留所有词元计算概率，显示概率最高的三个。"""
    model.eval()
    if len(text) >= CONFIG["max_position_embeddings"] or set(text) - set(alphabet):
        raise ValueError("前缀最多 63 字，且只能使用训练字表中的字")
    ids = torch.tensor([encode(text, alphabet)], device=next(model.parameters()).device)
    logits = model(input_ids=ids).logits[0, -1]
    probs, indices = logits.softmax(-1).topk(3)
    vocab = ["<pad>", "<bos>", "<eos>", *alphabet]
    return [
        (vocab[i] if i < len(vocab) else f"<{i}>", p)
        for i, p in zip(indices.tolist(), probs.tolist())
    ]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_run(folder):
    report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    _, _, abc, data_hash = corpus()
    if (
        report.get("data_sha256") != data_hash
        or report.get("alphabet") != abc
        or report.get("config") != CONFIG
    ):
        raise ValueError("训练配置、字表或数据已改变")
    return report


def reload_best(folder, device):
    report = read_run(folder)
    if report.get("weights_sha256"):
        if report["weights_sha256"] != digest(folder / "best.safetensors"):
            raise ValueError("权重与实验报告不匹配")
    elif "format_version" in report:
        raise ValueError("缺少权重摘要")
    else:
        import warnings

        warnings.warn("旧版报告没有权重摘要，只能复核验证成绩", stacklevel=2)
    model = _restore(folder, device)
    if not report.get("weights_sha256"):
        _, dev, abc, _ = corpus()
        actual = measure(model, batch_ids(dev, abc, device))
        if actual["hits"] != report["validation"]["hits"] or not math.isclose(
            actual["loss"], report["validation"]["loss"], rel_tol=1e-4, abs_tol=1e-5
        ):
            raise ValueError("旧版验证成绩与权重不符")
    return model


def _restore(folder, device):
    model = initialize()
    state = load_file(str(folder / "best.safetensors"), device="cpu")
    state["lm_head.weight"] = state["model.embed_tokens.weight"]
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def train(folder, device="cpu", steps=120, peak=0.0005, *, progress=None):
    if steps not in (40, 120, 240) or peak not in (0.00015, 0.0003, 0.0005):
        raise ValueError("请选择本课支持的训练步数和峰值学习率")
    train_rows, dev_rows, alphabet, data_hash = corpus()
    model = initialize().to(device)
    train_ids = batch_ids(train_rows, alphabet, device)
    dev_ids = batch_ids(dev_rows, alphabet, device)
    draws = torch.Generator().manual_seed(SEED)
    optimizer = torch.optim.AdamW(model.parameters(), lr=peak, weight_decay=0.01)
    folder.mkdir(parents=True, exist_ok=False)
    before = measure(model, dev_ids)
    report = {
        "seed": SEED,
        "batch": BATCH,
        "steps": steps,
        "peak": peak,
        "config": CONFIG,
        "device": str(device),
        "data_sha256": data_hash,
        "alphabet": alphabet,
        "parameters": sum(p.numel() for p in model.parameters()),
        "initial": before,
        "prediction_before": predict(model, alphabet, PREFIX),
    }
    best = math.inf
    with (folder / "curve.jsonl").open("x", encoding="utf-8") as log:
        for step in range(1, steps + 1):
            model.train()
            lr = learning_rate(step, peak)
            optimizer.param_groups[0]["lr"] = lr
            idx = torch.randint(len(train_ids), (BATCH,), generator=draws)
            batch = train_ids[idx]
            optimizer.zero_grad(set_to_none=True)
            # MiniMind 内部已把标签向前对齐，外部无需再移位。
            loss = model(input_ids=batch, labels=batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            optimizer.step()
            point = {"step": step, "lr": lr, "loss": loss.item()}
            if step % 10 == 0:
                dev = measure(model, dev_ids)
                point["dev"] = dev
                print(
                    f"{step:3d}  lr {lr:.5f}  train {loss.item():.4f}  dev {dev['loss']:.4f}  首字 {dev['hits']}/{dev['count']}"
                )
                if dev["loss"] < best:
                    best = dev["loss"]
                    report["best_step"] = step
                    # 嵌入与输出共享同一矩阵，文件中只保存一次。
                    state = {
                        k: v.cpu().contiguous()
                        for k, v in model.state_dict().items()
                        if k != "lm_head.weight"
                    }
                    save_file(state, str(folder / "best.safetensors"))
            if progress is not None:
                progress(
                    "pretrain",
                    step,
                    lr,
                    point["loss"],
                    point.get("dev", {}).get("loss"),
                )
            print(json.dumps(point, allow_nan=False), file=log, flush=True)
    restored = _restore(folder, device)
    selected = measure(restored, dev_ids)
    if not math.isclose(selected["loss"], best, rel_tol=1e-4, abs_tol=1e-5):
        raise RuntimeError("重新载入后验证损失不一致")
    report.update(
        format_version=2,
        weights_sha256=digest(folder / "best.safetensors"),
        validation=selected,
        prefix=PREFIX,
        prediction_after=predict(restored, alphabet, PREFIX),
    )
    (folder / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return report
