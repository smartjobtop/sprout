"""第 70、71 课。先调温，按 Top-K 截断并归一化，再用 Top-P。"""
import torch


def distribution(logits, temperature=1.0, k=0, p=1.0):
    if not (
        0 < temperature < float("inf") and 0 <= k <= logits.size(-1) and 0 < p <= 1
    ):
        raise ValueError("温度为正，k 在词表范围内，p 在 (0,1] 内")
    scores, order = (logits / temperature).sort(descending=True)
    if k:
        scores[..., k:] = -torch.inf
    prob = scores.softmax(-1)
    # 前面已达到阈值才排除当前项，跨过阈值的那一项要保留。
    before = prob.cumsum(-1).roll(1, -1)
    before[..., 0] = 0
    prob = prob.masked_fill(before >= p, 0)
    return torch.zeros_like(prob).scatter(-1, order, prob / prob.sum(-1, keepdim=True))


@torch.inference_mode()
def generate(model, tokens, limit=8, *, greedy=True, **sampling):
    if tokens.shape[0] != 1 or not tokens.size(1) or limit < 0:
        raise ValueError("逐句生成，需要非空前缀和非负步数")
    model.eval()
    cache = None
    result = []
    for _ in range(limit):
        logits, _, cache = model(tokens, cache=cache)
        last = logits[:, -1]
        tokens = (
            last.argmax(-1, keepdim=True)
            if greedy
            else torch.multinomial(distribution(last, **sampling), 1)
        )
        result.append(tokens.item())
        if result[-1] == 2:
            break
    return result
