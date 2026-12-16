"""两种宽度 × 三种监督 × 三种存储精度。量化层按需还原，矩阵乘仍用 FP32。"""

import gc
import math
from hashlib import sha256
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from safetensors.torch import save, load_file
from . import experiment as exp, lab, replay
from .tasks import STUDENT, TEMP, active, MiniMindConfig, MiniMindForCausalLM

WIDTHS = (32, 64)
METHODS = ("direct", "soft", "hybrid")
ARMS = {method + str(width): (method, width) for width in WIDTHS for method in METHODS}
BITS = (32, 8, 4)


def student(name):
    torch.manual_seed(exp.SEED)
    return MiniMindForCausalLM(
        MiniMindConfig(**(STUDENT | {"hidden_size": ARMS[name][1]}))
    )


def objective(logits, targets, soft, method):
    if method == "direct":
        return F.cross_entropy(logits, targets)
    kd = (
        F.kl_div(
            F.log_softmax(logits / TEMP, dim=-1),
            F.softmax(soft / TEMP, dim=-1),
            reduction="batchmean",
        )
        * TEMP**2
    )
    if method == "soft":
        return kd
    if method != "hybrid":
        raise ValueError("未知监督方式")
    return (kd + F.cross_entropy(logits, targets)) / 2


def fit(name, folder, device, data, dev, teacher, progress):
    method, _ = ARMS[name]
    model = student(name).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    rng = torch.Generator().manual_seed(exp.SEED)
    best = math.inf
    for step in range(1, 101):
        model.train()
        opt.zero_grad(set_to_none=True)
        indices = torch.randint(len(data[0][0]), (exp.BATCH,), generator=rng)
        total = 0.0
        for (x, y), idx in zip(data, indices.chunk(2)):
            inputs = x[idx]
            logits, target = active(model(input_ids=inputs).logits, y[idx])
            soft = None
            if method != "direct":
                with torch.no_grad():
                    soft, _ = active(teacher(input_ids=inputs).logits, y[idx])
            term = objective(logits, target, soft, method) / 2
            term.backward()
            total += term.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        val = None
        if step % 10 == 0:
            model.eval()
            with torch.no_grad():
                val = sum(replay.loss(model, d, slice(None)).item() for d in dev) / 2
            if val < best:
                lab.save(model, folder / (name + ".safetensors"))
                best = val
        progress(name, step, 0.002, total, val)


class PackedLinear(nn.Module):
    """逐行对称量化，保留一份行刻度。INT4 在一个字节中交错存放两个值。"""

    def __init__(self, weight, bits):
        super().__init__()
        if bits not in (4, 8) or weight.shape[1] % 2:
            raise ValueError("量化规格不符")
        self.bits = bits
        limit = (1 << (bits - 1)) - 1
        scale = weight.abs().amax(1, keepdim=True) / limit
        scale = torch.where(scale > 0, scale, torch.ones_like(scale))
        codes = (weight / scale).round().clamp(-limit, limit).to(torch.int8)
        if bits == 4:
            unsigned = (codes + 7).to(torch.uint8)
            codes = unsigned[:, ::2] | (unsigned[:, 1::2] << 4)
        self.register_buffer("scale", scale)
        self.register_buffer("codes", codes)

    def forward(self, x):
        q = self.codes
        if self.bits == 4:
            q = torch.stack((q & 15, q >> 4), dim=-1).flatten(1).to(torch.int8) - 7
        return F.linear(x, q.float() * self.scale)


def variant(name, folder, bits):
    if bits not in BITS:
        raise ValueError("位宽不符")
    model = lab.restore(student(name), folder / (name + ".safetensors")).requires_grad_(
        False
    )
    return pack(model, bits)


def pack(model, bits):
    if bits != 32:
        for path, layer in list(model.model.layers.named_modules()):
            if isinstance(layer, nn.Linear):
                if layer.bias is not None:
                    raise ValueError("仅支持无偏置投影")
                model.model.layers.set_submodule(
                    path, PackedLinear(layer.weight.detach(), bits)
                )
    return model.eval()


def serialize(model):
    # 输入嵌入和 lm_head 共享存储，只写一份。
    state = {
        k: v.contiguous()
        for k, v in model.state_dict().items()
        if k != "lm_head.weight"
    }
    return save(state)


def reload(name, bits, path):
    model = student(name)
    if bits not in BITS:
        raise ValueError("位宽不符")
    pack(model, bits)
    state = load_file(str(path))
    state["lm_head.weight"] = state["model.embed_tokens.weight"]
    model.load_state_dict(state, strict=True)
    return model.eval()


def measure(name, bits, folder, short, device):
    model = variant(name, folder, bits)
    digest = sha256(serialize(model)).hexdigest()
    gc.collect()
    torch.cuda.synchronize(device)
    baseline = torch.cuda.memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)
    elapsed = replay.benchmark(model.to(device), short)
    peak = torch.cuda.max_memory_allocated(device) - baseline
    return dict(ms=elapsed, peak=peak, sha256=digest)


def run(folder: Path, device, progress):
    rows, dev, abc, _ = exp.corpus()
    folder.mkdir(parents=True, exist_ok=False)
    exp.train(folder / "base", device, progress=progress)
    data, validation = replay.sets(rows, abc, device), replay.sets(dev, abc, device)
    replay.fit("mixed", folder, device, data, validation, progress)
    teacher = replay.reload("mixed", folder, device).requires_grad_(False)
    for name in ARMS:
        fit(name, folder, device, data, validation, teacher, progress)
    del teacher
    timing = {
        f"{name}_{bits}": measure(name, bits, folder, validation[0], device)
        for name in ARMS
        for bits in BITS
    }
    lab.write(folder / "timing.json", timing)
