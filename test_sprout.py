import json
import tempfile
import unittest
from pathlib import Path

import torch

from sprout.experiment import (
    PREFIX,
    batch_ids,
    corpus,
    encode,
    initialize,
    learning_rate,
    measure,
    predict,
    reload_best,
    train,
)


class LessonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.train, cls.dev, cls.abc, _ = corpus()

    def test_encoding_and_schedule(self):
        self.assertEqual(len(self.abc), 50)
        self.assertFalse(set(self.train) & set(self.dev))
        self.assertEqual(len(encode(PREFIX, self.abc)), 10)
        self.assertEqual(learning_rate(1, 0.0005), 0.00005)
        self.assertEqual(learning_rate(10, 0.0005), learning_rate(40, 0.0005))

    def test_no_peeking_and_shift(self):
        model = initialize().eval()
        ids = batch_ids([PREFIX + "喵喵声。"], self.abc, "cpu")
        self.assertEqual(sum(p.numel() for p in model.parameters()), 451328)
        with torch.inference_mode():
            scores = model(input_ids=ids, labels=ids)
            prefix = model(input_ids=ids[:, :10])
            torch.testing.assert_close(
                prefix.logits[:, -1], scores.logits[:, 9], atol=1e-5, rtol=1e-5
            )
            loss = torch.nn.functional.cross_entropy(scores.logits[0, :-1], ids[0, 1:])
            torch.testing.assert_close(loss, scores.loss)
        with self.assertRaises(ValueError):
            predict(model, self.abc, "未收录")

    def test_checkpoint_reproduces_best_validation(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d) / "tiny"
            result = train(folder, steps=40)
            points = [
                json.loads(s) for s in (folder / "curve.jsonl").read_text().splitlines()
            ]
            self.assertEqual(len(points), 40)
            checked = [p for p in points if "dev" in p]
            self.assertEqual([p["step"] for p in checked], [10, 20, 30, 40])
            self.assertEqual(
                result["best_step"],
                min(checked, key=lambda p: p["dev"]["loss"])["step"],
            )
            model = reload_best(folder, "cpu")
            scored = measure(model, batch_ids(self.dev, self.abc, "cpu"))
            self.assertAlmostEqual(
                scored["loss"], result["validation"]["loss"], places=5
            )
            self.assertLess(scored["loss"], result["initial"]["loss"])
            with self.assertRaises(FileExistsError):
                train(folder, steps=40)


if __name__ == "__main__":
    unittest.main()
