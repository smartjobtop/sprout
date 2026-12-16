import unittest
import torch
from sprout.hand import basics
from sprout.hand.tokenizer import Tokenizer, merge
from sprout.hand.model import SIZES, count, SproutLM
from sprout.hand.layers import Attention, RMSNorm, rotate, attend, SwiGLU
from sprout.hand.generate import distribution, generate
from sprout.hand.train import samples, compare


class Hand(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(39)

    def test_gradient(self):
        self.assertEqual(basics.slope(), (8, -8))
        net = basics.TinyNet()
        y = net(torch.ones(4, 2))
        self.assertEqual(y.shape, (4, 1))
        y.sum().backward()
        self.assertIsNotNone(net.hidden.W.grad)

    def test_tokens(self):
        rows = ["小猫小猫", "小猫叫"]
        for rounds in (0, 1, 5):
            tok = Tokenizer(rows, rounds)
            for row in rows:
                self.assertEqual(tok.decode(tok.encode(row)), row)
            with self.assertRaises(KeyError):
                tok.encode("雪")
        self.assertEqual(merge([1, 1, 1], (1, 1), 7), [7, 1])
        self.assertFalse(Tokenizer(["猫", "猫", "猫"], 1).rules)
        self.assertEqual(len(Tokenizer(rows, 1).encode(rows[0])), 2)

    def test_table(self):
        p = basics.bigram([[0, 1], [0, 1], [0, 0]], 2)
        self.assertAlmostEqual(p[0, 1].item(), 0.6)
        w = torch.ones(3, 2, requires_grad=True)
        basics.lookup(w, torch.tensor([2, 2])).sum().backward()
        torch.testing.assert_close(w.grad[2], torch.tensor([2.0, 2.0]))

    def test_mask(self):
        x = torch.zeros(3, 1)
        torch.testing.assert_close(
            attend(x, x, torch.tensor([[1.0], [3.0], [5.0]])),
            torch.tensor([[1.0], [2.0], [3.0]]),
        )
        for kv in (1, 2, 4):
            layer = Attention(16, 4, kv)
            y, (k, _) = layer(torch.randn(1, 5, 16))
            self.assertEqual(k.shape, (1, kv, 5, 4))
            self.assertEqual(y.shape[-1], 16)
        with self.assertRaises(ValueError):
            Attention(16, 4, 3)

    def test_layers(self):
        x = torch.randn(2, 4, 8)
        torch.testing.assert_close(rotate(x, 7).norm(dim=-1), x.norm(dim=-1))
        torch.testing.assert_close(RMSNorm(8)(x).square().mean(-1), torch.ones(2, 4))
        self.assertEqual(SwiGLU(8, 24)(x).shape, x.shape)

    def test_causal(self):
        _, ids = samples("cpu")
        model = SproutLM()
        out = model(ids, labels=ids)
        prefix = model(ids[:, :8])
        torch.testing.assert_close(prefix.logits, out.logits[:, :8])
        rest = model(ids[:, 8:], cache=prefix.cache)
        torch.testing.assert_close(rest.logits, out.logits[:, 8:])
        loss = torch.nn.functional.cross_entropy(
            out.logits[:, :-1].flatten(0, 1), ids[:, 1:].flatten()
        )
        torch.testing.assert_close(out.loss, loss)
        loss.backward()
        self.assertTrue(
            all(
                w.grad is not None and w.grad.isfinite().all()
                for w in model.parameters()
            )
        )

    def test_sampling(self):
        v = torch.tensor([0.6, 0.3, 0.1]).log()
        torch.testing.assert_close(
            distribution(v, p=0.8), torch.tensor([2 / 3, 1 / 3, 0.0])
        )
        self.assertEqual(distribution(v, k=1).tolist(), [1.0, 0.0, 0.0])
        with self.assertRaises(ValueError):
            distribution(v, temperature=0)
        ids = torch.tensor([[1, 4]])
        model = SproutLM()
        steps = generate(model, ids, 3)
        for i in steps:
            self.assertEqual(i, model(ids).logits[0, -1].argmax().item())
            ids = torch.cat([ids, torch.tensor([[i]])], 1)

    def test_capacity(self):
        with torch.device("meta"):
            for key in SIZES:
                model = SproutLM(key)
                self.assertEqual(sum(w.numel() for w in model.parameters()), count(key))
                self.assertIs(model.lm_head.weight, model.model.embed_tokens.weight)
        self.assertEqual(count("base"), 451328)

    def test_parity(self):
        from sprout.experiment import initialize

        _, ids = samples("cpu")
        compare(SproutLM(), initialize(), ids)
