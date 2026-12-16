"""把同一训练集改成短问答，并比较完整回答、LoRA 和软标签。"""

import torch
import torch.nn.functional as F
from torch import nn

from .experiment import CONFIG, SEED, encode
from .model_minimind import MiniMindConfig, MiniMindForCausalLM

STUDENT = dict(CONFIG, hidden_size=64, num_hidden_layers=1)
RANK = 8
ALPHA = 16
TEMP = 2.0


def examples(rows, abc, device, *, original=False):
    """返回未移位的输入和标签。提示包含开头，回答包含结束符。"""
    prompts, answers = [], []
    for row in rows:
        prompt = row[:9] if original else row[4:6] + "，" + row[:2] + "发出"
        answer = row[9:] if original else row[9] + "。"
        prompts.append(encode(prompt, abc))
        answers.append(encode(answer, abc)[1:] + [2])
    x = torch.tensor([p + a for p, a in zip(prompts, answers)], device=device)
    labels = x.clone()
    labels[:, : len(prompts[0])] = -100
    return x, labels


def active(logits, labels):
    """第 i 位预测第 i+1 位。手算损失时只保留回答对应的预测。"""
    targets = labels[:, 1:]
    mask = targets != -100
    return logits[:, :-1][mask], targets[mask]


def objective(scores, targets, teacher=None):
    hard = F.cross_entropy(scores, targets)
    if teacher is None:
        return hard
    soft = F.kl_div(
        F.log_softmax(scores / TEMP, dim=-1),
        F.softmax(teacher.detach() / TEMP, dim=-1),
        reduction="batchmean",
    )
    return 0.5 * hard + 0.5 * TEMP**2 * soft


@torch.inference_mode()
def greedy(model, prompts, limit):
    """自由生成。EOS 之后只补 0，保留提前结束和未结束两类错误。"""
    model.eval()
    if not 1 <= limit <= CONFIG["max_position_embeddings"] - prompts.size(1):
        raise ValueError("生成长度超出上下文预算")
    done = torch.zeros(len(prompts), dtype=torch.bool, device=prompts.device)
    tokens = prompts
    for _ in range(limit):
        nxt = model(input_ids=tokens).logits[:, -1].argmax(-1).masked_fill(done, 0)
        tokens = torch.cat((tokens, nxt[:, None]), 1)
        done |= nxt == 2
    return tokens[:, prompts.size(1) :]


@torch.inference_mode()
def score(model, data):
    x, y = data
    model.eval()
    loss = model(input_ids=x, labels=y).loss.item()
    start = (y[0] != -100).nonzero()[0].item()
    target = y[:, start:]
    generated = greedy(model, x[:, :start], target.size(1))
    return {
        "loss": loss,
        "first": int((generated[:, 0] == target[:, 0]).sum()),
        "exact": int((generated == target).all(-1).sum()),
        "ended": int((generated == 2).any(-1).sum()),
        "count": len(x),
    }


class LoRA(nn.Module):
    """冻结 W，初始 B 为零，输出为 Wx + (alpha/r) BAx。"""

    def __init__(self, base):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.down = nn.Linear(base.in_features, RANK, bias=False)
        self.up = nn.Linear(RANK, base.out_features, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return self.base(x) + (ALPHA / RANK) * self.up(self.down(x))


def attach(model):
    model.requires_grad_(False)
    torch.manual_seed(SEED)
    for layer in model.model.layers:
        attn = layer.self_attn
        for name in ("q_proj", "v_proj"):
            setattr(attn, name, LoRA(getattr(attn, name)).to(attn.k_proj.weight.device))
    return model


def student(device):
    torch.manual_seed(SEED)
    return MiniMindForCausalLM(MiniMindConfig(**STUDENT)).to(device)
