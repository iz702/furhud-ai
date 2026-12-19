"""Audit the tiny public demonstration, including the optimizer's actual inputs."""

import json
import math
import unittest
from collections import Counter
from itertools import chain, product
from unittest.mock import patch

import torch

from furhud_ai import engine, rates
from furhud_ai.ii.data import Corpus, base


class RateTests(unittest.TestCase):
    def test_splits_and_keys(self):
        def terms(groups):
            return {base(word) for group in groups for field in group for word in field.split()}

        self.assertTrue(terms(rates.TRAIN).isdisjoint(terms(rates.EVALUATION)))
        for groups in [rates.TRAIN, rates.EVALUATION]:
            rows, key = rates.stories(groups, "test")
            self.assertEqual(len(rows), 36)
            self.assertEqual(len({(q["context"], q["question"]) for q in rows}), 36)
            positions = Counter()
            for q, k in zip(rows, key, strict=True):
                self.assertEqual(set(q), {"context", "question", "choices", "id"})
                self.assertEqual(q["id"], k["id"])
                cargo = q["question"].removesuffix("؟").split()[-1]
                sentences = [s.split() for s in q["context"].rstrip(".").split(". ")]
                (owner,) = [s[1] for s in sentences if s[0] == "حمل" and s[-1] == cargo]
                (city,) = [s[-1] for s in sentences if s[0] == "سافر" and s[1] == owner]
                self.assertEqual(k["gold"], city)
                positions[q["question"], q["choices"].index(city)] += 1
            self.assertEqual(len(positions), 18)
            self.assertEqual(set(positions.values()), {2})

    def test_pairing_order_and_update(self):
        torch.set_num_threads(1)
        initial, batches, optimizers = [], [], []
        initialize, batch, adamw = engine.initialize, Corpus.batch, torch.optim.AdamW

        def start(branch, reader, seed):
            model = initialize(branch, reader, seed)
            initial.append((branch, reader, seed, engine.state_sha256(model)))
            batches.append([])
            return model

        def observe(data, ix):
            if (data.answers >= 0).all():
                batches[-1].append(ix.tolist())
            return batch(data, ix)

        def optimizer(*args, **kwargs):
            optimizers.append((kwargs["lr"], kwargs["weight_decay"]))
            return adamw(*args, **kwargs)

        with (
            patch.object(engine, "initialize", start),
            patch.object(Corpus, "batch", observe),
            patch("torch.optim.AdamW", optimizer),
        ):
            result = rates.experiment(seed=0)
        json.dumps(result, allow_nan=False)
        design = list(product(("AS", "AR", "G"), (0.0007, 0.002)))
        runs = result["runs"]
        self.assertEqual([(r["reader"], r["rate"]) for r in runs], design)
        self.assertEqual(optimizers, [(rate, 0.01) for _, rate in design])
        self.assertEqual(len(batches[0]), 6)
        for ep in (0, 3):
            indices = chain.from_iterable(batches[0][ep : ep + 3])
            self.assertEqual(sorted(indices), list(range(36)))
        self.assertTrue(all(b == batches[0] for b in batches))
        self.assertEqual(len({i[-1] for i in initial}), 1)
        for row, actual in zip(runs, initial, strict=True):
            a, b = row["initial"], row["final"]
            self.assertEqual(actual, ("ii", row["reader"], 0, a["state_sha256"]))
            self.assertNotEqual(a["state_sha256"], b["state_sha256"])
            self.assertEqual(a["questions"], b["questions"])
            self.assertEqual(b["questions"], 36)
            self.assertAlmostEqual(row["change_pp"], (b["correct"] - a["correct"]) * 100 / 36)
            self.assertTrue(all(math.isfinite(x["nll"]) and x["nll"] >= 0 for x in (a, b)))
        for low, high in zip(runs[::2], runs[1::2], strict=True):
            self.assertEqual(low["initial"], high["initial"])
            self.assertNotEqual(low["final"]["state_sha256"], high["final"]["state_sha256"])

    def test_tutorial_learning_regression(self):
        # Post hoc software check after inspecting these seeds. No statistical test.
        torch.set_num_threads(1)
        for seed in range(3):
            for run in rates.experiment(seed)["runs"]:
                with self.subTest(seed=seed, reader=run["reader"], rate=run["rate"]):
                    self.assertLess(run["epoch_losses"][-1], run["epoch_losses"][0])
                    self.assertGreater(run["final"]["correct"], run["initial"]["correct"])
                    self.assertGreater(run["final"]["correct"], run["final"]["questions"] / 3)
