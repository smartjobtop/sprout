import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F

from sprout.experiment import corpus, initialize, reload_best
from sprout.lab import run, verify
from sprout.tasks import active, attach, examples, objective, student


class AdvancedLessons(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.rows, cls.dev, cls.abc, _ = corpus()

    def test_prompt_is_ignored_but_eos_is_trained(self):
        ids, labels = examples(self.rows[:2], self.abc, "cpu")
        self.assertTrue((labels[:, :8] == -100).all())
        self.assertTrue((labels[:, -1] == 2).all())
        out = initialize()(input_ids=ids, labels=labels)
        logits, target = active(out.logits, labels)
        self.assertEqual(len(target), 6)
        torch.testing.assert_close(out.loss, F.cross_entropy(logits, target))

    def test_adapter_is_identity_at_start_and_base_is_frozen(self):
        model = initialize().eval()
        ids, labels = examples(self.rows[:2], self.abc, "cpu")
        before = model(input_ids=ids).logits.detach()
        tuned = attach(model)
        out = tuned(input_ids=ids, labels=labels)
        torch.testing.assert_close(before, out.logits)
        out.loss.backward()
        self.assertEqual(
            sum(p.numel() for p in tuned.parameters() if p.requires_grad), 7168
        )
        self.assertTrue(
            all(p.grad is None for p in tuned.parameters() if not p.requires_grad)
        )
        self.assertGreater(
            tuned.model.layers[0].self_attn.q_proj.up.weight.grad.abs().sum().item(), 0
        )

    def test_student_is_smaller_and_teacher_gets_no_gradient(self):
        self.assertEqual(sum(p.numel() for p in student("cpu").parameters()), 65760)
        target = torch.tensor([1, 0])
        scores = torch.randn(2, 4, requires_grad=True)
        teacher = scores.detach().clone().requires_grad_()
        loss = objective(scores, target, teacher)
        torch.testing.assert_close(loss, 0.5 * F.cross_entropy(scores, target))
        loss.backward()
        self.assertIsNone(teacher.grad)

    def test_reject_inconsistent_data(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "bad.json"
            bad = self.rows.copy()
            bad[0] = bad[0][:9] + bad[12][9:]
            p.write_text(json.dumps({"train": bad, "dev": self.dev}))
            with patch("sprout.experiment.SAMPLES", p), self.assertRaises(ValueError):
                corpus()

    def test_end_to_end_and_mismatched_files(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "lesson"
            events = []
            report = run(path, "cpu", progress=lambda *args: events.append(args))
            self.assertEqual(
                [(e[0], e[1]) for e in events],
                [
                    (stage, step)
                    for stage, limit in [
                        ("pretrain", 120),
                        ("sft", 100),
                        ("lora", 100),
                        ("hard", 100),
                        ("kd", 100),
                        ("visual", 160),
                    ]
                    for step in range(1, limit + 1)
                ],
            )
            self.assertEqual(sum(e[4] is not None for e in events), 52)
            self.assertGreater(
                report["runs"]["sft"]["exact"], report["base_prompt"]["exact"]
            )
            self.assertGreater(report["visual"]["matched"], report["visual"]["swapped"])
            self.assertLess(
                report["runs"]["lora"]["bytes"], report["runs"]["sft"]["bytes"]
            )
            self.assertIn(
                "<polyline", (path / "report.html").read_text(encoding="utf-8")
            )
            with self.assertRaises(FileExistsError):
                run(path, "cpu")
            (path / "base" / "best.safetensors").write_bytes(b"wrong checkpoint")
            with self.assertRaisesRegex(ValueError, "权重"):
                reload_best(path / "base", "cpu")
            with self.assertRaisesRegex(ValueError, "摘要"):
                verify(path, "cpu")
