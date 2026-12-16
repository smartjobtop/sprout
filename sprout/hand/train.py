"""第 69、72–74 课。训练只由 GPU Worker 调用，检查点只保留基础档。"""
import json
from pathlib import Path
import torch
from safetensors.torch import save_file, load_file
from .model import SproutLM, SIZES, count
from .tokenizer import Tokenizer


def samples(device):
    data = json.loads(Path(__file__).parents[1].joinpath("samples.json").read_bytes())
    tok = Tokenizer(data["train"])

    def encode(rows):
        return torch.tensor([[1, *tok.encode(row), 2] for row in rows], device=device)

    return encode(data["train"]), encode(data["dev"])


def update(model, batch, optimizer, step):
    model.train()
    lr = 0.0005 * min(step / 10, 1)
    optimizer.param_groups[0]["lr"] = lr
    optimizer.zero_grad(set_to_none=True)
    loss = model(batch, labels=batch).loss
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    return lr, loss.item()


def fit(size, train, dev, folder, progress):
    torch.manual_seed(39)
    rng = torch.Generator().manual_seed(39)
    model = SproutLM(size).to(train.device)
    assert sum(p.numel() for p in model.parameters()) == count(size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0005, weight_decay=0.01)
    best = float("inf")
    for step in range(1, 121):
        rows = torch.randint(len(train), (16,), generator=rng)
        lr, loss = update(model, train[rows], optimizer, step)
        validation = None
        if step % 10 == 0:
            model.eval()
            with torch.no_grad():
                validation = model(dev, labels=dev).loss.item()
            if validation < best and size == "base":
                best = validation
                state = {
                    k: v.cpu().contiguous()
                    for k, v in model.state_dict().items()
                    if k != "lm_head.weight"
                }
                save_file(state, str(folder / "best.safetensors"))
        progress(
            "pretrain" if size == "base" else "hand" + size, step, lr, loss, validation
        )


def run(folder, device, progress):
    if device != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("请从工厂提交到自有 CUDA 节点")
    folder.mkdir()
    train, dev = samples(device)
    for size in SIZES:
        torch.cuda.reset_peak_memory_stats()
        fit(size, train, dev, folder, progress)


@torch.inference_mode()
def compare(model, reference, ids):
    """同权重实现对照。只使用验证输入，不比较两次训练的高低。"""
    model.eval()
    reference.eval()
    reference.load_state_dict(model.state_dict(), strict=True)
    scores = model(ids).logits
    other = reference(input_ids=ids).logits
    prefix = model(ids[:, :-1])
    cached = model(ids[:, -1:], cache=prefix.cache).logits
    gaps = {
        "reference": (scores - other).abs().max().item(),
        "cache": (scores[:, -1:] - cached).abs().max().item(),
    }
    if not all(v <= 1e-4 for v in gaps.values()):
        raise ValueError("同权重实现或 KV 缓存不一致")
    return gaps


if __name__ == "__main__":
    import argparse
    from ..experiment import initialize

    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, help="可选，解压的基础档权重")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(39)
    model = SproutLM()
    if args.weights:
        state = load_file(str(args.weights))
        state["lm_head.weight"] = state["model.embed_tokens.weight"]
        model.load_state_dict(state, strict=True)
    print({size: count(size) for size in SIZES})
    print(compare(model, initialize(), samples("cpu")[1]))
