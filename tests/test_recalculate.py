"""Verify the standalone recalculation with real summaries and hand-computable counts."""

import json
import runpy
import unittest
from copy import deepcopy
from pathlib import Path

import torch

from furhud_ai import rates

_script = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts" / "check_rates.py"))
recalculate = _script["recalculate"]


class RecalculationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.report = json.loads(json.dumps(rates.experiment(0), allow_nan=False))

    def test_six_runs(self):
        changes, gaps = recalculate(self.report)
        self.assertEqual(len(changes), 6)
        for r in self.report["runs"]:
            self.assertAlmostEqual(changes[r["reader"], r["rate"]], r["change_pp"])
        for gap in gaps.values():
            self.assertAlmostEqual(gap["mixed"] + gap["reversed"], 2 * gap["matched_mean"])

    def test_assignment_direction_and_order(self):
        # Artificial unit-test counts avoid a false pass if all real endpoints coincide.
        report = deepcopy(self.report)
        for r, hits in zip(report["runs"], (27, 18, 18, 9, 9, 36), strict=True):
            r["final"]["correct"] = hits
            r["change_pp"] = (hits - r["initial"]["correct"]) * 100 / 36
        report["runs"].reverse()
        _, gaps = recalculate(report)
        self.assertEqual(
            gaps["AS"],
            {
                "mixed": -25,
                "matched_low": 50,
                "matched_high": -50,
                "matched_mean": 0,
                "reversed": 25,
            },
        )
        self.assertEqual(gaps["AR"]["matched_mean"], -25)
        self.assertEqual(gaps["AR"]["mixed"], -50)
        self.assertEqual(gaps["AR"]["reversed"], 0)

    def test_bad_pairing_counts_or_digests(self):
        for case in ("missing", "duplicate", "start", "end", "same", "pair", "delta", "counts"):
            with self.subTest(case=case):
                report = deepcopy(self.report)
                rows = report["runs"]
                a, b = rows[:2]
                if case == "missing":
                    rows.pop()
                elif case == "duplicate":
                    rows[-1] = a
                elif case == "start":
                    a["initial"]["state_sha256"] = "0" * 64
                elif case == "end":
                    a["final"]["state_sha256"] = a["initial"]["state_sha256"]
                elif case == "same":
                    a["final"]["state_sha256"] = b["final"]["state_sha256"]
                elif case == "pair":
                    a["initial"]["nll"] += 1
                elif case == "delta":
                    a["change_pp"] += 1
                else:
                    a["final"]["correct"] = 37
                with self.assertRaises(ValueError):
                    recalculate(report)

    def test_b_bound_only(self):
        bound = _script["b_bound"]
        boundary = _script["sensitivity"]()
        self.assertAlmostEqual(bound(5), 1.942988108, places=8)
        self.assertEqual(bound(5), bound(-5))
        self.assertAlmostEqual(boundary, 41.751300526, places=8)
        self.assertLess(bound(boundary - 1e-8), 1120)
        self.assertGreater(bound(boundary + 1e-8), 1120)
