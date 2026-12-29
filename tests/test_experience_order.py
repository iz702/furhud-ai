"""Known-answer and isolation checks for the CPU sensor exercise."""

import io
import json
import math
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from importlib.metadata import version
from unittest.mock import patch

import torch

from furhud_ai import experience_order as order
from furhud_ai.experience_order import experiment as ex
from furhud_ai.experience_order.__main__ import main
from furhud_ai.experience_order.metrics import KEYS, SWAPS


def known():
    return [(key, 1.0 if key[-2] == "A" else -1.0) for key in KEYS]


class Measurements(unittest.TestCase):
    def test_strict_order_separation_and_fixed_decisions(self):
        def flags(*values):
            keys = [k for pair in SWAPS for k in pair]
            result = order.quartet(dict(zip(keys, values, strict=True)))
            return result["ordered"], result["separable"], result["four_of_four"]

        self.assertEqual(flags(4, 3, 2, 1), (True, False, False))
        self.assertEqual(flags(4, 1, 3, 2), (True, True, False))
        self.assertEqual(flags(4, -1, 3, -2), (True, True, True))
        self.assertEqual(flags(2, 2, 3, -2), (False, False, False))
        self.assertEqual(flags(2, 0, 3, -2), (True, True, False))
        with self.assertRaises(ValueError):
            order.quartet({})
        with self.assertRaises(ValueError):
            flags(-1, math.nan, 1, -1)

    def test_tie_is_half_only_for_individual_accuracy(self):
        row = order.summarize([(0, 0, known())], worlds=1, fits=1, threshold=1)
        self.assertEqual(row["ties"], 4)
        self.assertEqual(row["accuracy"]["all"], {"n": 8, "credit2": 12, "accuracy": 0.75})
        self.assertEqual(row["quartets"]["successes"], 0)
        self.assertEqual(row["ordered"], 1)
        self.assertEqual(order.decide(1, 1), "tie")
        self.assertEqual(order.credit2("tie", "C"), 1)

    def test_accuracy_difference_and_direction(self):
        scores = [(key, 1 if key[-1] == "A" else -1) for key in KEYS]
        for sign in (-1, 1):
            rows = [(0, 0, [(k, sign * s) for k, s in scores])]
            data = order.summarize(rows, worlds=1, fits=1)
            self.assertEqual(data["accuracy"]["repeat"]["n"], 4)
            self.assertEqual(data["accuracy"]["change"]["n"], 4)
            self.assertEqual(data["accuracy"]["all"]["accuracy"], 0.5)
            self.assertEqual(data["change_minus_repeat_pp"], -100 * sign)

    def test_missing_duplicate_unexpected_corrupt_and_reordered(self):
        rows = known()
        self.assertEqual(order.octet(reversed(rows)), order.octet(rows))
        for bad in (rows[:-1], [rows[1], *rows[1:]], rows + [("ZZ-AC", 1)]):
            with self.assertRaises(ValueError):
                order.octet(bad)
        for bad in (True, None, "A", math.nan, math.inf, -math.inf, 10**400):
            with self.assertRaises(ValueError):
                order.octet([(KEYS[0], bad)] + rows[1:])
            with self.assertRaises(ValueError):
                order.decide(1, bad)
        with self.assertRaises(ValueError):
            order.credit2("B", "A")

    def test_frequency_keeps_zero_and_repeated_units(self):
        rows = [(i, j, j < i) for i in range(3) for j in range(2)]
        counts = order.coverage(reversed(rows), worlds=3, fits=2)
        self.assertEqual(counts["frequency"], [1, 1, 1])
        self.assertEqual(counts["per_world"], [0, 1, 2])
        self.assertEqual(counts["successes"], 3)
        self.assertEqual(counts["covered"], counts["once"] + counts["repeated"])
        self.assertEqual(counts["covered"], 2)

    def test_empty_denominators_and_malformed_budgets_fail(self):
        for worlds, fits in ((0, 1), (1, 0), (1, 1)):
            with self.assertRaises(ValueError):
                order.summarize([], worlds=worlds, fits=fits)
        trial = (0, 0, True)
        for bad in ([trial, trial], [(1, 0, False)], [(0, -1, False)], [(0, 0, 1)]):
            with self.assertRaises(ValueError):
                order.coverage(bad, worlds=1, fits=1)


class SensorRun(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        threads = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(1)
        cls.train, cls.probe, cls.test = order.generate(211)
        cls.fitted = order.fit(cls.train, cls.probe, 211)
        cls.detail = order.measure(cls.fitted, cls.test, intervene=True)

    def test_packet_identity_disjoint_splits_and_common_tail(self):
        signals = torch.cat((self.train, self.probe.flatten(0, 1), self.test))
        self.assertEqual(signals.shape[-1], 3)
        packets = signals[:, 0, :6, (0, 2)].reshape(-1, 6)
        self.assertEqual(packets.unique(dim=0).shape, packets.shape)
        for i, key in enumerate(KEYS):
            row = signals[:, i]
            self.assertTrue(torch.equal(row[:, 6:], signals[:, 0, 6:]))
            self.assertFalse(row[:, 6:, :2].any())
            for j, rule in enumerate(key[-2:]):
                block = row[:, 3 * j : 3 * j + 3]
                self.assertTrue(
                    torch.equal(block[..., 1], block[..., 0] * (1 if rule == "A" else -1))
                )
        for a, c in SWAPS:
            self.assertTrue(
                torch.equal(signals[:, KEYS.index(a), :6].roll(3, 1), signals[:, KEYS.index(c), :6])
            )

    def test_separate_storage_and_malformed_fixtures(self):
        pointers = {x.untyped_storage().data_ptr() for x in (self.train, self.probe, self.test)}
        self.assertEqual(len(pointers), 3)
        corrupt = self.test.clone()
        corrupt[0, 0, 0, 1] = torch.nan
        for bad in (self.test[:0], self.test[:, :-1], corrupt):
            with self.assertRaises(ValueError):
                order.measure(self.fitted, bad)
        with self.assertRaises(ValueError):
            order.fit(self.train, self.probe[:0], 211)

    def test_no_batch_position_future_or_display_input(self):
        # Shuffle stories, remove all other rows, and replace the unobserved suffix.
        controller = self.fitted.controller
        x = self.test.flatten(0, 1)
        states = controller(x)
        changed = x.flip(0).clone()
        changed[:, 6:] += 30
        torch.testing.assert_close(controller(changed)[:, :6].flip(0), states[:, :6])
        reader = self.fitted.readers["probe"][0][0]
        self.assertEqual(tuple(reader.weights.shape), (ex.WIDTH,))
        single = controller(x[3:4, :8])[0, -1]
        torch.testing.assert_close(reader(single), reader(states[:, 7])[3])
        self.assertEqual(controller.gru.input_size, 3)

    def test_frozen_measurement_and_threshold(self):
        before = {k: v.clone() for k, v in self.fitted.controller.state_dict().items()}
        with patch.object(ex, "ridge", side_effect=AssertionError("test-time fitting")):
            moved = order.measure(self.fitted, self.test, threshold=1e6)
        self.assertEqual(moved["controller"], self.detail["controller"])
        for old, new in zip(self.detail["readouts"], moved["readouts"], strict=True):
            self.assertEqual(old["ordered"], new["ordered"])
            self.assertEqual(old["separable"], new["separable"])
            self.assertEqual(new["quartets"]["successes"], 0)
        for k, v in self.fitted.controller.state_dict().items():
            self.assertTrue(torch.equal(v, before[k]))
        self.assertFalse(any(p.requires_grad for p in self.fitted.controller.parameters()))

    def test_controls_cannot_feed_the_probe(self):
        original = ex.controls

        def inverted(x, tap):
            return {k: -v for k, v in original(x, tap).items()}

        with patch.object(ex, "controls", inverted):
            changed = order.measure(self.fitted, self.test)
        self.assertNotEqual(changed["controls"], self.detail["controls"])
        for key in ("controller", "readouts", "example"):
            self.assertEqual(changed[key], self.detail[key])
        self.assertIsNot(self.fitted.readers["shuffled"][0][0], self.fitted.readers["probe"][0][0])

    def test_first_packet_oracle_gets_every_story(self):
        for world in self.test:
            values = (world[:, :3, 0] * world[:, :3, 1]).sum(1).tolist()
            scored = order.octet(zip(KEYS, values, strict=True))
            self.assertEqual(sum(r["strict"] for r in scored["stories"].values()), 8)
            self.assertTrue(scored["quartet"]["four_of_four"])

    def test_fit_diagnostics_against_actual_labels_and_head(self):
        with patch.object(ex, "ridge", wraps=ex.ridge) as calls:
            fitted = order.fit(self.train, self.probe, 211)
        self.assertEqual(len(calls.call_args_list), 18)
        for i, row in enumerate(fitted.diagnostics["shuffle_agreement"]):
            labels = [c.args[1] for c in calls.call_args_list[i * 6 : (i + 1) * 6]]
            for j in (1, 2):
                self.assertTrue(torch.equal(labels[j], labels[0]))
                self.assertTrue(torch.equal(labels[j + 3], labels[3]))
            self.assertEqual(int(labels[3].sum()), 0)
            matches = int((labels[0] == labels[3]).sum())
            self.assertEqual(row, {"fit": i, "n": 96, "matches": matches, "fraction": matches / 96})
        model = fitted.controller
        logits = model.head(model(self.train.flatten(0, 1)[:, :6])[:, -1]).flatten()
        truth = [1 if key[-1] == "A" else -1 for key in KEYS] * len(self.train)
        hits = sum(a == b for a, b in zip(logits.sign().tolist(), truth, strict=True))
        train = fitted.diagnostics["controller_train"]
        self.assertEqual(train["n"], 256)
        self.assertEqual(train["strict_second"], hits)
        self.assertEqual(train["accuracy"], hits / 256)

    def test_analytic_controls_use_their_own_budget(self):
        for row in self.detail["controls"]:
            self.assertEqual(row["octets"], 8)
            self.assertEqual(row["ordered"], 0)
            self.assertEqual(row["separable"], 0)
            self.assertEqual(row["quartets"]["successes"], 0)
            expected = 0.75 if row["reader"] == "sum" else 0.5
            self.assertEqual(row["accuracy"]["all"]["accuracy"], expected)
            self.assertEqual(row["quartets"]["fits_per_world"], 1)
            if row["reader"] == "sum":
                self.assertEqual(row["ties"], 32)
                self.assertEqual(row["accuracy"]["change"]["accuracy"], 0.5)
            else:
                self.assertEqual(row["accuracy"]["change"]["accuracy"], 0)
            self.assertEqual(row["accuracy"]["repeat"]["accuracy"], 1)

    def test_full_crossing_and_recomputable_example(self):
        cells = {(r["reader"], r["fit_tap"], r["test_tap"]) for r in self.detail["readouts"]}
        self.assertEqual(
            cells,
            {(name, t, u) for name in ("probe", "shuffled") for t in (0, 2, 4) for u in (0, 2, 4)},
        )
        for row in self.detail["readouts"]:
            self.assertEqual(row["octets"], 24)
            self.assertEqual(row["accuracy"]["all"]["n"], 192)
            self.assertLessEqual(row["quartets"]["successes"], row["separable"])
            self.assertLessEqual(row["separable"], row["ordered"])
        example = self.detail["example"]
        values = [(k, v["score"]) for k, v in example["stories"].items()]
        self.assertEqual(order.octet(values)["quartet"], example["quartet"])

    def test_zero_and_matched_shifts(self):
        zero, along, matched = self.detail["intervention"]
        for field in (
            "norm",
            "mean_probe_shift",
            "mean_head_shift",
            "probe_switches",
            "head_switches",
        ):
            self.assertEqual(zero[field], 0)
        for row in (zero, along, matched):
            for name in ("probe", "head"):
                self.assertAlmostEqual(row[f"mean_{name}_shift"], row[f"expected_{name}_shift"])
            self.assertLessEqual(abs(row["head_probe_cosine"]), 1.0)
        self.assertAlmostEqual(along["norm"], matched["norm"])
        self.assertAlmostEqual(along["norm"], 0.25)
        self.assertAlmostEqual(matched["mean_probe_shift"], 0)
        probe = self.fitted.readers["probe"][0][0]
        self.assertAlmostEqual(along["mean_probe_shift"], 0.25 * probe.weights.norm().item())
        with self.assertRaises(ValueError):
            ex.directions(ex.Probe(torch.zeros_like(probe.weights), probe.bias))

    def test_large_integer_threshold_uses_the_same_decision_rule(self):
        for threshold in (10**30, -(10**30)):
            data = order.measure(self.fitted, self.test, threshold=threshold, intervene=True)
            self.assertTrue(all(row["probe_switches"] == 0 for row in data["intervention"]))
            self.assertTrue(all(c["quartets"]["successes"] == 0 for c in data["readouts"]))

    def test_seed_replay_and_random_state_isolation(self):
        state = torch.random.get_rng_state()
        report = order.run(seed=211, intervene=True)
        for key, value in self.detail.items():
            self.assertEqual(report[key], value)
        self.assertTrue(torch.equal(torch.random.get_rng_state(), state))
        self.assertFalse(torch.equal(order.generate(212)[0], self.train))


class Interface(unittest.TestCase):
    def cli(self, *args, stdin="", status=None):
        out, err = io.StringIO(), io.StringIO()
        with (
            patch.object(sys, "argv", ["exercise", *args]),
            patch.object(sys, "stdin", io.StringIO(stdin)),
            redirect_stdout(out),
            redirect_stderr(err),
        ):
            if status is None:
                main()
            else:
                with self.assertRaises(SystemExit) as exc:
                    main()
                self.assertEqual(exc.exception.code, status)
        return out.getvalue(), err.getvalue()

    def test_help_and_rejected_options(self):
        self.assertIn("--threshold", self.cli("--help", status=0)[0])
        for bad in (
            ("--json", "--interactive"),
            ("--threshold", "nan"),
            ("--seed", "-1"),
            ("--threshold", "inf"),
            ("--seed", "4294967296"),
            ("--interactive", "--intervene"),
        ):
            out, err = self.cli(*bad, status=2)
            self.assertEqual(out, "")
            self.assertIn("error", err)

    def test_json_is_one_object_with_denominators(self):
        out, _ = self.cli("--json", "--seed", "31")
        self.assertEqual(len(out.splitlines()), 1)
        data = json.loads(out)
        self.assertEqual(
            (data["seed"], data["version"], data["schema_version"]), (31, version("furhud-ai"), 1)
        )
        self.assertEqual(len(data["readouts"]), 18)
        self.assertIsNone(data["intervention"])

    def test_interactive_repeat_swap_invalid_then_quit(self):
        out, _ = self.cli(
            "--interactive", "--language", "en", stdin="XX\nAC\nnan\nYX\nCC\n1\nXY\nAC\n0\nq\n"
        )
        for text in (
            "finite cut",
            "YX-CC   threshold=1.0",
            "XY-AC   threshold=0.0",
            "4/4=",
            "both=",
        ):
            self.assertIn(text, out)
