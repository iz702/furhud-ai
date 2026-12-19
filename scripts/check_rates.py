"""Recalculate the tiny demonstration from a rates --json file using only Python."""

import argparse
import json
import math
import re
from itertools import product
from pathlib import Path

READERS = ("AS", "AR", "G")
LOW, HIGH = 0.0007, 0.0020
CELLS = tuple(product(READERS, (LOW, HIGH)))


def _check(condition, reason):
    if not condition:
        raise ValueError(reason)


def _number(x):
    return type(x) in (float, int) and math.isfinite(x)


def _check_score(score):
    _check(type(score["questions"]) is int and score["questions"] == 36, "expected 36 questions")
    for field in ("correct", "ties"):
        _check(type(score[field]) is int and 0 <= score[field] <= 36, f"invalid {field}")
    _check(_number(score["nll"]) and score["nll"] >= 0, "invalid evaluation NLL")
    _check(re.fullmatch("[0-9a-f]{64}", score["state_sha256"]), "invalid state digest")


def recalculate(report):
    """Audit the stored summaries. The file cannot authenticate tensors or rescore items."""
    _check(type(report["seed"]) is int and 0 <= report["seed"] < 2**32, "invalid seed")
    _check(
        (report["epochs"], report["batch_size"], report["train_questions"]) == (2, 12, 36),
        "unexpected training design",
    )
    cells = {}
    starts = set()
    for run in report["runs"]:
        cell = run["reader"], run["rate"]
        _check(cell in CELLS and cell not in cells, "unknown or duplicate reader/rate")
        before, after = run["initial"], run["final"]
        _check_score(before)
        _check_score(after)
        starts.add(before["state_sha256"])
        _check(before["state_sha256"] != after["state_sha256"], "unchanged model state")
        losses = run["epoch_losses"]
        _check(
            isinstance(losses, list)
            and len(losses) == 2
            and all(_number(v) and v >= 0 for v in losses),
            "expected two finite nonnegative losses",
        )
        change = 100 * (after["correct"] - before["correct"]) / 36
        _check(
            _number(run["change_pp"]) and abs(run["change_pp"] - change) <= 1e-10,
            "reported change disagrees with counts",
        )
        cells[cell] = run
    _check(len(cells) == 6, "expected all six cells")
    _check(len(starts) == 1, "initial state digests differ")
    for reader in READERS:
        low, high = (cells[reader, rate] for rate in (LOW, HIGH))
        _check(low["initial"] == high["initial"], "inconsistent paired baseline")
        _check(
            low["final"]["state_sha256"] != high["final"]["state_sha256"],
            "identical endpoint digests across rates",
        )

    changes = {}
    final = {}
    for cell in CELLS:
        run = cells[cell]
        final[cell] = run["final"]["correct"]
        changes[cell] = 100 * (final[cell] - run["initial"]["correct"]) / 36

    # Subtract counts before scaling. The matched average weights both rates equally.
    contrasts = {}
    for reader in ("AS", "AR"):
        lo, hi = final[reader, LOW], final[reader, HIGH]
        g_lo, g_hi = final["G", LOW], final["G", HIGH]
        contrasts[reader] = {
            "mixed": 100 * (lo - g_hi) / 36,
            "matched_low": 100 * (lo - g_lo) / 36,
            "matched_high": 100 * (hi - g_hi) / 36,
            "matched_mean": 100 * ((lo - g_lo) + (hi - g_hi)) / 72,
            "reversed": 100 * (hi - g_lo) / 36,
        }
    return changes, contrasts


def b_bound(mean_pp):
    """Best-case upper bound for the specified Paper III B comparison at 84 starts."""
    return math.fsum((1 + w * abs(mean_pp) / 400) ** 84 for w in (0.15, 0.45, 0.75, 0.99)) / 4


def sensitivity():
    """Bisect the monotone upper bound at the strict threshold of 1120."""
    left, right = 0.0, 100.0
    for _ in range(60):
        middle = (left + right) / 2
        if b_bound(middle) > 1120:
            right = middle
        else:
            left = middle
    return right


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "file", nargs="?", type=Path, help="output of python -m furhud_ai.rates --json"
    )
    parser.add_argument(
        "--sensitivity", action="store_true", help="also check the Paper III B bound"
    )
    args = parser.parse_args()
    if args.file is None and not args.sensitivity:
        parser.error("provide a JSON file or --sensitivity")
    if args.file is not None:
        try:
            report = json.loads(args.file.read_text(encoding="utf-8"))
            changes, contrasts = recalculate(report)
        except (OSError, KeyError, TypeError, ValueError, OverflowError) as exc:
            parser.error(f"Cannot verify the miniature experiment ({exc})")
        print(f"Illustrative raw accuracy, seed {report['seed']}, 36 questions, one template.")
        print("All six cells checked. Same initial digest, changed endpoint digests.")
        print("Final minus initial accuracy (percentage points)")
        for (reader, rate), delta in changes.items():
            print(f"{reader:2}  {rate:.4f}  {delta:+.4f}")
        print("Final reader minus G (pp). L = 0.0007, H = 0.0020.")
        print("        mixed L/H   L/L        H/H        matched mean   reversed H/L")
        for reader, d in contrasts.items():
            print(
                f"{reader} - G  {d['mixed']:+9.4f}  {d['matched_low']:+9.4f}  "
                f"{d['matched_high']:+9.4f}  {d['matched_mean']:+13.4f}  {d['reversed']:+13.4f}"
            )
        print("Summaries only. No item-level rescoring or inference about the historical study.")
    if args.sensitivity:
        print("Separate Paper III sensitivity calculation for B only, independent of the demo.")
        print("Mean over w in {0.15, 0.45, 0.75, 0.99} of (1 + w * |mean_pp| / 400)^84.")
        print(f"At 5 pp the upper bound is {b_bound(5):.9f}. The rule requires > 1120.")
        print(f"Best-case boundary for |mean| is approximately {sensitivity():.9f} pp.")
        print("Exceeding the boundary is necessary but insufficient. This is not a power estimate.")


if __name__ == "__main__":
    main()
