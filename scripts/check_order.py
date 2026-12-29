"""Validate the installed, non-interactive example from stdin in the CPU checks."""

import json
import sys
from importlib.metadata import version

from furhud_ai.experience_order import decide, octet
from furhud_ai.records import unique_fields

data = json.load(sys.stdin, object_pairs_hook=unique_fields)
if data["version"] != version("furhud-ai") or data["schema_version"] != 1 or data["seed"] != 211:
    sys.exit("Unexpected experience-order version or seed")
if len(data["readouts"]) != 18 or len(data["controls"]) != 6:
    sys.exit("Missing experience-order measurements")
if {(r["reader"], r["fit_tap"], r["test_tap"]) for r in data["readouts"]} != {
    (name, t, u) for name in ("probe", "shuffled") for t in (0, 2, 4) for u in (0, 2, 4)
}:
    sys.exit("Missing or repeated probe measurement")
for row in data["readouts"] + data["controls"]:
    q = row["quartets"]
    expected = 24 if row["reader"] in ("probe", "shuffled") else 8
    if not (
        q["attempts"] == row["octets"] == expected
        and q["worlds"] == len(q["per_world"]) == 8
        and q["fits_per_world"] == len(q["frequency"]) - 1 == expected // 8
        and sum(q["frequency"]) == 8
        and q["frequency"] == [q["per_world"].count(i) for i in range(len(q["frequency"]))]
        and q["successes"] == sum(q["per_world"])
        and q["covered"] == q["once"] + q["repeated"] == 8 - q["frequency"][0]
        and q["successes"] <= row["separable"] <= row["ordered"] <= expected
    ):
        sys.exit("Inconsistent experience-order counts")
    acc = row["accuracy"]
    for group, size in (("change", 4), ("repeat", 4), ("all", 8)):
        part = acc[group]
        if not (
            part["n"] == size * expected
            and 0 <= part["accuracy"] == part["credit2"] / (2 * part["n"]) <= 1
        ):
            sys.exit("Incorrect credit or denominator")
    if acc["all"]["credit2"] != acc["change"]["credit2"] + acc["repeat"]["credit2"]:
        sys.exit("Credits do not add up")
    difference = acc["change"]["accuracy"] - acc["repeat"]["accuracy"]
    if row["change_minus_repeat_pp"] != 100 * difference:
        sys.exit("Incorrect percentage-point difference")
if data["threshold"] != 0:
    sys.exit("The analytic identities require a zero threshold")
if {(r["reader"], r["test_tap"]) for r in data["controls"]} != {
    (name, t) for name in ("sum", "recency") for t in (0, 2, 4)
}:
    sys.exit("Unexpected controls or measurement taps")
for row in data["controls"]:
    expected = (0.75, 0.5, 32) if row["reader"] == "sum" else (0.5, 0, 0)
    acc = row["accuracy"]
    if (
        (acc["all"]["accuracy"], acc["change"]["accuracy"], row["ties"]) != expected
        or acc["repeat"]["accuracy"] != 1
        or any((row["ordered"], row["separable"], row["quartets"]["successes"]))
    ):
        sys.exit("Analytic zero-threshold control failed")

example = data["example"]
stories = example["stories"]
measured = octet((key, row["score"]) for key, row in stories.items())
if measured["quartet"] != example["quartet"]:
    sys.exit("Quartet disagrees with example scores")

# Validation only. This oracle has privileged access to the first packet.
oracle = []
for key, story in stories.items():
    if any(story[k] != v for k, v in measured["stories"][key].items()):
        sys.exit("First-rule decision disagrees with example scores")
    if story["head_choice"] != decide(story["head_score"]):
        sys.exit("Second-rule decision disagrees with example scores")
    evidence = sum(x * y for x, y, _ in story["signals"][:3])
    oracle.append((key, evidence))
positive = octet(oracle)
if not (
    all(r["strict"] for r in positive["stories"].values())
    and all(positive["quartet"][k] for k in ("four_of_four", "separable", "ordered"))
):
    sys.exit("First-packet oracle must pass 8/8")
print(
    "Sensor exercise passed the JSON and denominator checks. Analytic controls and 8/8 oracle passed."
)
