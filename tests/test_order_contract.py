"""Strict cut boundaries and the connection between saved scores and the display."""

import io
import json
import sys
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import torch

from furhud_ai.experience_order import decide, quartet
from furhud_ai.experience_order.__main__ import interactive, main


class StrictCut(unittest.TestCase):
    def test_acca_open_interval_and_orientation(self):
        # Truth in this order is A,C,C,A. Higher scores indicate A.
        keys = ("XY-AC", "YX-CA", "XY-CA", "YX-AC")
        for values in ((6, 2, 3, 5), (3, 2, 3, 5), (3, 2, 4, 5)):
            scores = dict(zip(keys, values, strict=True))
            s1, s2, s3, s4 = values
            lower, upper = max(s2, s3), min(s1, s4)
            for cut in (0, lower, 4, upper):
                result = quartet(scores, cut)
                self.assertTrue(result["ordered"])
                self.assertEqual(result["separable"], lower < upper)
                self.assertEqual(result["four_of_four"], lower < cut < upper)
        # For a C-positive source, orient both scores and cut before calling quartet.
        raw = dict(zip(keys, (-6, -2, -3, -5), strict=True))
        raw_cut = -4
        oriented = {key: -score for key, score in raw.items()}
        self.assertTrue(quartet(oriented, -raw_cut)["four_of_four"])
        self.assertFalse(quartet(oriented, raw_cut)["four_of_four"])
        self.assertEqual(decide(5, 4), decide(6, 4))


class Display(unittest.TestCase):
    def show(self, text, report, arabic=False):
        with patch.object(sys, "stdin", io.StringIO(text)), redirect_stdout(io.StringIO()) as out:
            interactive(report, arabic)
        return out.getvalue()

    def test_quit_or_eof_at_any_prompt(self):
        for prefix in ("", "XY\n", "XY\nAC\n"):
            for end in ("", "q\nXY\nAC\n0\n"):
                shown = self.show(prefix + end, {"threshold": 0.0})
                self.assertEqual(shown.count("(q)"), prefix.count("\n") + 1)
                self.assertNotIn("4/4=", shown)

    def test_json_matches_both_displays_after_invalid_input(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        with (
            patch.object(sys, "argv", ["exercise", "--json", "--seed", "211"]),
            redirect_stdout(io.StringIO()) as out,
        ):
            main()
        report = json.loads(out.getvalue())
        self.assertEqual(report["design"]["units"]["change_minus_repeat_pp"], "percentage points")
        story = report["example"]["stories"]["XY-AC"]
        for arabic in (False, True):
            shown = self.show("bad\nXY\nbad\nAC\ninf\n0\nq\n", report, arabic)
            self.assertEqual(shown.count("4/4="), 1)
            self.assertIn(
                f"second=C  head={story['head_score']}  choice={story['head_choice']}", shown
            )
            self.assertIn(
                f"> XY-AC  first=A  score={story['score']}  choice={story['choice']}  "
                f"{story['credit2']}/2",
                shown,
            )
        tied = self.show(f"XY\nAC\n{story['score']}\nq\n", report)
        self.assertIn("choice=tie  1/2", tied)
        self.assertIn("4/4=False", tied)
