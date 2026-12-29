"""Small, keyed measurements for a two-packet exercise.

XY-AC means X under rule A followed by Y under C. A has a positive score.
Each quartet changes the order of two *intact* packets within each swap pair.
"""

import math

ORDERS = ("XY", "YX")
CASES = ("AA", "AC", "CA", "CC")
KEYS = tuple(f"{order}-{case}" for order in ORDERS for case in CASES)
SWAPS = (("XY-AC", "YX-CA"), ("YX-AC", "XY-CA"))


def finite(value):
    try:
        valid = type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        valid = False
    if not valid:
        raise ValueError("use finite numeric scores and thresholds")
    return value


def decide(score, threshold=0.0):
    """Classify a score without inspecting a key, label or another score."""
    finite(score)
    finite(threshold)
    return "A" if score > threshold else "C" if score < threshold else "tie"


def credit2(choice, truth):
    """Return twice the individual credit. A tie can never be a strict hit."""
    if choice not in ("A", "C", "tie") or truth not in ("A", "C"):
        raise ValueError("invalid choice or truth")
    return 1 if choice == "tie" else 2 * int(choice == truth)


def quartet(scores, threshold=0.0):
    """Measure fixed decisions, pair order and the existence of an open cut."""
    if set(scores) != {key for pair in SWAPS for key in pair}:
        raise ValueError("need exactly two intact swap pairs")
    for score in scores.values():
        finite(score)
    pairs = []
    for pos, neg in SWAPS:
        a, c = scores[pos], scores[neg]
        strict = decide(a, threshold) == "A" and decide(c, threshold) == "C"
        pairs.append({"positive": pos, "negative": neg, "ordered": a > c, "both": strict})
    return {
        "pairs": pairs,
        "four_of_four": all(p["both"] for p in pairs),
        "ordered": all(p["ordered"] for p in pairs),
        "separable": min(scores[a] for a, _ in SWAPS) > max(scores[c] for _, c in SWAPS),
    }


def octet(rows, threshold=0.0):
    """Score one complete family. Fail on missing, duplicate or unknown keys."""
    scores = {}
    for key, score in rows:
        if key not in KEYS or key in scores:
            raise ValueError("unknown or duplicate story")
        scores[key] = finite(score)
    if len(scores) != len(KEYS):
        raise ValueError("incomplete octet")
    stories = {}
    for key in KEYS:
        first, second = key[-2:]
        choice = decide(scores[key], threshold)
        stories[key] = {
            "score": scores[key],
            "first": first,
            "second": second,
            "choice": choice,
            "credit2": credit2(choice, first),
            "strict": choice == first,
        }
    mixed = {k: scores[k] for pair in SWAPS for k in pair}
    return {"stories": stories, "quartet": quartet(mixed, threshold)}


def coverage(rows, *, worlds, fits):
    """Rows are (world, fit, strict success). Reject incomplete budgets."""
    if type(worlds) is not int or type(fits) is not int or min(worlds, fits) <= 0:
        raise ValueError("need a positive number of worlds and fits")
    seen = set()
    counts = [0] * worlds
    for world, fit, success in rows:
        if (
            type(world) is not int
            or not 0 <= world < worlds
            or type(fit) is not int
            or not 0 <= fit < fits
            or type(success) is not bool
        ):
            raise ValueError("invalid world, fit or outcome")
        if (world, fit) in seen:
            raise ValueError("duplicate attempt")
        seen.add((world, fit))
        counts[world] += success
    if len(seen) != worlds * fits:
        raise ValueError("incomplete attempt budget")
    histogram = [counts.count(k) for k in range(fits + 1)]
    return {
        "worlds": worlds,
        "fits_per_world": fits,
        "attempts": len(seen),
        "successes": sum(counts),
        "per_world": counts,
        "frequency": histogram,
        "covered": worlds - histogram[0],
        "once": histogram[1],
        "repeated": sum(histogram[2:]),
    }


def summarize(rows, *, worlds, fits, threshold=0.0):
    """Aggregate one fixed measurement cell. All counts retain denominators."""
    attempts = []
    groups = {name: {"credit2": 0, "n": 0} for name in ("repeat", "change", "all")}
    ordered = separable = ties = 0
    for world, fit, scores in rows:
        family = octet(scores, threshold)
        quartet_result = family["quartet"]
        attempts.append((world, fit, quartet_result["four_of_four"]))
        ordered += quartet_result["ordered"]
        separable += quartet_result["separable"]
        for story in family["stories"].values():
            name = "repeat" if story["first"] == story["second"] else "change"
            ties += story["choice"] == "tie"
            for group in (groups[name], groups["all"]):
                group["credit2"] += story["credit2"]
                group["n"] += 1
    counts = coverage(attempts, worlds=worlds, fits=fits)
    for group in groups.values():
        group["accuracy"] = group["credit2"] / (2 * group["n"])
    return {
        "quartets": counts,
        "ordered": ordered,
        "separable": separable,
        "ties": ties,
        "octets": counts["attempts"],
        "accuracy": groups,
        "change_minus_repeat_pp": 100
        * (groups["change"]["accuracy"] - groups["repeat"]["accuracy"]),
    }
