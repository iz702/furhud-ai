"""Audit the update rule independently of the stored score fixtures."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from furhud_ai.config import SEEDS
from furhud_ai.engine import initialize, predict, resolve_rate, state_sha256, train
from furhud_ai.records import ENCODERS, MAX_BYTES, MAX_RECORD, MAX_ROWS, read, terminal, validate
from furhud_ai.ship import read_scene


class InputTests(unittest.TestCase):
    def test_file_budgets(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "rows.jsonl"
            path.write_bytes(b" " * (MAX_RECORD + 1))
            for loader in (read, read_scene):
                with self.assertRaisesRegex(ValueError, "64 KiB"):
                    loader(path)
            path.write_bytes(b"{}\n" * (MAX_ROWS + 1))
            with self.assertRaisesRegex(ValueError, "4096"):
                read(path)
            line = b" " * (MAX_RECORD - 1) + b"\n"
            path.write_bytes(line * (MAX_BYTES // MAX_RECORD) + b"\n")
            with self.assertRaisesRegex(ValueError, "8 MiB"):
                read(path)

    def test_reject_capacity_before_tensors(self):
        for branch, variant in (("structure", "A"), ("ii", "AS")):
            row = read(Path(__file__).resolve().parents[1] / "examples" / f"{branch}.jsonl")[0]
            row["context"] = " ".join(row["choices"]) + ". " + ("س " * 128 + ". ") * 20
            model = initialize(branch, variant, SEEDS[branch])
            with patch.object(ENCODERS[branch], "Corpus") as corpus:
                with self.assertRaisesRegex(ValueError, "batch too large"):
                    predict(branch, model, [row])
                with self.assertRaisesRegex(ValueError, "batch too large"):
                    train(branch, variant, 1, [dict(row, gold=row["choices"][0])])
                corpus.assert_not_called()

    def test_padding_budgets(self):
        row = dict(id="r", context="س ص ع " + "م" * 96, question="م", choices=["س", "ص", "ع"])
        rows = [dict(row, id=str(n)) for n in range(1200)]
        validate("ii", rows, batch_size=32)
        with self.assertRaisesRegex(ValueError, "batch too large"):
            validate("ii", rows, batch_size=128)
        training = [dict(item, gold="ص") for item in rows]
        with self.assertRaisesRegex(ValueError, "corpus too large"):
            validate("ii", training, train=True, batch_size=32)

    def test_printable_arabic_and_escaped_controls(self):
        text = "فُرْهُد" + chr(27) + chr(0x202E) + chr(0x2066)
        clean = terminal(text)
        self.assertTrue(clean.startswith("فُرْهُد"))
        self.assertTrue(clean.isprintable())
        self.assertEqual(json.loads(terminal(json.dumps(text, ensure_ascii=False))), text)


class TrainingTests(unittest.TestCase):
    def test_explicit_and_default_learning_rates(self):
        torch.set_num_threads(1)
        for branch, kind, default, alternate in [
            ("structure", "A", 0.002, 0.0007),
            ("ii", "AS", 0.0007, 0.002),
        ]:
            with self.subTest(branch=branch):
                rows = read(
                    Path(__file__).resolve().parents[1] / "examples" / f"{branch}-train.jsonl"
                )
                args = (branch, kind, SEEDS[branch], rows)
                implicit, losses = train(*args, epochs=2)
                explicit, expected = train(*args, epochs=2, learning_rate=default)
                self.assertEqual(losses, expected)
                self.assertEqual(state_sha256(implicit), state_sha256(explicit))
                optimizer = torch.optim.AdamW
                with patch("torch.optim.AdamW", wraps=optimizer) as observed:
                    changed, _ = train(*args, epochs=2, learning_rate=alternate)
                self.assertEqual(observed.call_args.kwargs["lr"], alternate)
                self.assertNotEqual(state_sha256(implicit), state_sha256(changed))
                self.assertEqual(resolve_rate(branch, kind), default)

    def test_invalid_learning_rate(self):
        for rate in [False, True, 0, -0.5, 1e-100, 1e100, float("nan"), float("inf"), "0.001"]:
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                resolve_rate("ii", "AS", rate)

    def test_batch_order_padding_and_loss_derivative(self):
        torch.set_num_threads(1)
        for branch, kind, rate in [("structure", "A", 0.002), ("ii", "AS", 0.0007)]:
            seed = SEEDS[branch]
            rows = read(Path(__file__).resolve().parents[1] / "examples" / f"{branch}-train.jsonl")
            for i, q in enumerate(rows):
                q["context"] += (
                    " " + (q["context"].split(".")[1].strip() + ". ") * (0, 1, 3, 6)[i % 4]
                )
            corpus = ENCODERS[branch].Corpus
            capture = []
            gradients = []
            orders = []
            ce = torch.nn.functional.cross_entropy
            batch = corpus.batch
            optimizer = torch.optim.AdamW

            def observe_optimizer(*args, optimizer=optimizer, rate=rate, **kwargs):
                opt = optimizer(*args, **kwargs)
                self.assertEqual(opt.defaults["betas"], (0.9, 0.999))
                self.assertEqual(opt.defaults["lr"], rate)
                self.assertEqual(opt.defaults["weight_decay"], 0.01)
                return opt

            def observe_batch(ds, ix, orders=orders, batch=batch):
                self.assertEqual(ds.shape[0], 9)
                orders.extend(ix.tolist())
                return batch(ds, ix)

            def observe_loss(z, target, gradients=gradients, capture=capture, ce=ce):
                expected = z.detach().softmax(-1)
                expected[torch.arange(len(target)), target] -= 1
                capture.append(expected / len(target))
                z.register_hook(lambda grad: gradients.append(grad.detach().clone()))
                return ce(z, target)

            with (
                patch.object(corpus, "batch", observe_batch),
                patch("torch.optim.AdamW", observe_optimizer),
                patch("torch.nn.functional.cross_entropy", observe_loss),
            ):
                train(branch, kind, seed, rows, epochs=2, batch_size=8)
            self.assertEqual(len(gradients), 8)
            self.assertEqual(len(capture), 8)
            for actual, expected in zip(gradients, capture, strict=True):
                torch.testing.assert_close(actual, expected, atol=1e-8, rtol=1e-5)
            expected_order = []
            for ep in (1, 2):
                stream = [seed, ep] if branch == "structure" else [seed, ep, 8801]
                expected_order.extend(np.random.default_rng(stream).permutation(32).tolist())
            self.assertEqual(orders, expected_order)
