"""Preference objectives on tensors. Inputs are answer-only log probabilities."""
import torch
from torch.nn import functional as F


def dpo(chosen, rejected, ref_chosen, ref_rejected, beta=0.5):
    relative = chosen - rejected - (ref_chosen - ref_rejected).detach()
    return -F.logsigmoid(beta * relative).mean()


def clipped_gain(new, old, advantage, eps=0.2):
    ratio = (new - old.detach()).exp()
    adv = advantage.detach()
    return torch.minimum(ratio * adv, ratio.clamp(1 - eps, 1 + eps) * adv).mean()


def group_advantages(rewards):
    centered = rewards - rewards.mean(dim=-1, keepdim=True)
    std = rewards.std(dim=-1, keepdim=True, correction=0)
    return centered / std.masked_fill(std == 0, 1)


def check():
    a, b, c, d = [torch.tensor(float(x), requires_grad=True) for x in [-1, -4, -1, -2]]
    loss = dpo(a, b, c, d)
    torch.testing.assert_close(loss, torch.tensor(0.31326169))
    loss.backward()
    assert a.grad < 0 and b.grad > 0 and c.grad is None and d.grad is None
    gains = clipped_gain(
        torch.log(torch.tensor([0.75, 0.25])),
        torch.log(torch.tensor([0.5, 0.5])),
        torch.tensor([2.0, -2.0]),
    )
    torch.testing.assert_close(gains, torch.tensor(0.4))
    adv = group_advantages(torch.tensor([[1.0, 1.0, 1.0], [0.0, 2.0, 4.0]]))
    torch.testing.assert_close(adv[0], torch.zeros(3))
    torch.testing.assert_close(adv[1], torch.tensor([-1.2247449, 0.0, 1.2247449]))
    return loss.item(), gains.item(), adv.tolist()


if __name__ == "__main__":
    print(check())
