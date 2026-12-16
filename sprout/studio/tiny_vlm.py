"""Forward and gradient checks on synthetic pixels. No parameter updates."""
import torch
from torch import nn
from torch.nn import functional as F
from ..hand.model import SproutLM


class TinyVLM(nn.Module):
    """16x16 grayscale image → 16 visual tokens → causal text decoder."""

    def __init__(self):
        super().__init__()
        self.encoder = nn.Conv2d(1, 32, kernel_size=4, stride=4)
        self.positions = nn.Parameter(torch.randn(1, 16, 32) * 0.02)
        self.projector = nn.Linear(32, 128)
        self.decoder = SproutLM().requires_grad_(False)

    def forward(self, image, question, answer):
        batch = image.size(0)
        if image.shape != (batch, 1, 16, 16) or not batch:
            raise ValueError("expected nonempty [batch,1,16,16]")
        if any(
            t.ndim != 2 or t.shape[0] != batch or not t.shape[1]
            for t in (question, answer)
        ):
            raise ValueError("expected nonempty text [batch,length]")
        features = self.encoder(image).flatten(2).transpose(1, 2)
        visual = self.projector(features + self.positions)
        text = self.decoder.model.embed_tokens(torch.cat([question, answer], dim=1))
        x = torch.cat([visual, text], dim=1)
        for block in self.decoder.model.layers:
            x, _ = block(x, None)
        # The last question state predicts the first answer token.
        start = visual.size(1) + question.size(1) - 1
        logits = self.decoder.lm_head(self.decoder.model.norm(x[:, start:-1]))
        loss = F.cross_entropy(logits.flatten(0, 1), answer.flatten())
        return logits, loss


def check():
    torch.manual_seed(104)
    model = TinyVLM()
    images = torch.stack([torch.eye(16), torch.eye(16).flip(0)])[:, None]
    q = torch.tensor([[1, 2, 3], [1, 2, 3]])
    a = torch.tensor([[4, 5], [4, 5]])
    logits, loss = model(images, q, a)
    assert logits.shape == (2, 2, 64) and torch.isfinite(loss)
    assert not torch.allclose(logits[0], logits[1])
    with torch.no_grad():
        changed, _ = model(images, q, a + 1)
        torch.testing.assert_close(changed[:, 0], logits[:, 0])
        torch.testing.assert_close(
            loss, -logits.log_softmax(-1).gather(-1, a.unsqueeze(-1)).mean()
        )
    loss.backward()
    for p in model.parameters():
        if p.requires_grad:
            assert (
                p.grad is not None
                and torch.isfinite(p.grad).all()
                and p.grad.norm() > 0
            )
        else:
            assert p.grad is None
    return {
        "shape": list(logits.shape),
        "loss": loss.item(),
        "encoder_grad": model.encoder.weight.grad.norm().item(),
    }


if __name__ == "__main__":
    print(check())
