"""8×8 合成图标 → 动物字向量 → 冻结语言模型预测叫声。"""

import torch
from torch import nn
from torch.nn import functional as F

from .experiment import CONFIG, SEED


def symbols(animal_ids, device, *, dev=False, seed=None):
    # 每个动物对应一根亮条。每一张图独立加噪，类别顺序固定。
    gen = torch.Generator().manual_seed(SEED + int(dev) if seed is None else seed)
    classes = torch.arange(8).repeat_interleave(2 if dev else 12)
    images = torch.eye(8)[classes, None, :].expand(-1, 8, -1)
    images = (images + torch.randn(images.shape, generator=gen) * 0.18).clamp(0, 1)
    return images.to(device), torch.tensor(animal_ids, device=device)[classes]


def projector(device):
    torch.manual_seed(SEED)
    return nn.Sequential(nn.Flatten(), nn.Linear(64, CONFIG["hidden_size"])).to(device)


def fit_projection(language, animal_ids, device, *, progress=None):
    embedding = language.model.embed_tokens
    language.eval().requires_grad_(False)
    images, ids = symbols(animal_ids, device)
    target = embedding(ids).detach()
    head = projector(device)
    opt = torch.optim.AdamW(head.parameters(), lr=0.01)
    for step in range(1, 161):
        loss = F.mse_loss(head(images), target)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if progress is not None:
            progress("visual", step, opt.param_groups[0]["lr"], loss.item(), None)
    return head


@torch.inference_mode()
def evaluate_projection(
    language, head, animal_ids, sound_ids, abc, device, *, seed=None
):
    from .experiment import encode

    # 只给固定的文字提示。把占位符替换为视觉向量，文字里没有动物名。
    images, _ = symbols(animal_ids, device, dev=True, seed=seed)
    tokens = torch.tensor(
        [encode("小小来到花田，发出", abc)] * len(images), device=device
    )
    expected = torch.tensor(sound_ids, device=device).repeat_interleave(2)

    def hits(batch):
        def insert(module, args, output):
            return torch.cat(
                (output[:, :2], head(batch)[:, None], output[:, 3:]), dim=1
            )

        handle = language.model.embed_tokens.register_forward_hook(insert)
        try:
            pred = language(input_ids=tokens).logits[:, -1].argmax(-1)
        finally:
            handle.remove()
        return int((pred == expected).sum())

    return {
        "matched": hits(images),
        "swapped": hits(images.roll(2, 0)),
        "count": len(images),
    }
