"""Fresh sensor signals, a CPU GRU and separate single-state ridge readouts."""

from dataclasses import dataclass
from importlib.metadata import version

import numpy as np
import torch
from torch import nn

from .metrics import KEYS, decide, finite, octet, summarize

WIDTH = 12
PULSES = 3
END = 2 * PULSES
TAPS = (0, 2, 4)
FIT_WORLDS = 12
FITS = 3
TRAIN_WORLDS = 32
TEST_WORLDS = 8
RIDGE = 0.05
DECAY = 0.75
DTYPE = torch.float64


def generate(seed):
    """Return three disjoint batches of [world, story, time, feature] signals.

    A packet's three bytes encode pulse signs and strengths. Sample without
    replacement. Exact sign-strength triples cannot recur as a complete
    packet across splits. The eight possible sign patterns can and do recur.
    Only the responses depend on the assigned rules. Keep each tail fixed.
    """
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("use an integer seed in [0, 2**32)")
    rng = np.random.default_rng([seed, 0])
    count = TRAIN_WORLDS + FITS * FIT_WORLDS + TEST_WORLDS
    ids = rng.choice(256**PULSES, size=(count, 2), replace=False)
    codes = (ids[..., None] >> (8 * np.arange(PULSES))) & 255
    pulses = np.where(codes < 128, -1, 1)
    strengths = ((codes % 128) + 1) / 128
    tails = rng.integers(1, 129, size=(count, TAPS[-1])) / 128
    signals = np.zeros((count, len(KEYS), END + TAPS[-1], 3))
    for row, key in enumerate(KEYS):
        for slot, (packet, rule) in enumerate(zip(key[:2], key[-2:], strict=True)):
            index = "XY".index(packet)
            block = signals[:, row, slot * PULSES : (slot + 1) * PULSES]
            block[..., 0] = pulses[:, index]
            block[..., 1] = pulses[:, index] * (1 if rule == "A" else -1)
            block[..., 2] = strengths[:, index]
        signals[:, row, END:, 2] = tails
    tensor = torch.from_numpy(signals)
    train, readout, test = tensor.split((TRAIN_WORLDS, FITS * FIT_WORLDS, TEST_WORLDS))
    # Do not keep the held-out partition in a training tensor's backing storage.
    return train.clone(), readout.reshape(FITS, FIT_WORLDS, *tensor.shape[1:]).clone(), test.clone()


def _check_fixture(signals, *leading):
    expected = (*leading, len(KEYS), END + TAPS[-1], 3)
    if (
        not isinstance(signals, torch.Tensor)
        or signals.shape != expected
        or signals.device.type != "cpu"
        or signals.dtype != DTYPE
        or not torch.isfinite(signals).all()
    ):
        raise ValueError(f"expected a finite CPU float64 batch of shape {expected}")


def _targets(position, worlds):
    return torch.tensor(
        [1 if k[position] == "A" else -1 for k in KEYS], dtype=DTYPE, device="cpu"
    ).repeat(worlds)


class Controller(nn.Module):
    """Learn the most recent rule at the end of the second packet."""

    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(3, WIDTH, batch_first=True, dtype=DTYPE, device="cpu")
        self.head = nn.Linear(WIDTH, 1, dtype=DTYPE, device="cpu")

    def forward(self, signals):
        states, _ = self.gru(signals)
        return states


@dataclass(frozen=True)
class Probe:
    weights: torch.Tensor
    bias: torch.Tensor

    def __call__(self, state):
        """One vector per observation. No labels, earlier states or packet IDs."""
        return state @ self.weights + self.bias


def ridge(states, labels):
    """Fixed penalty on slopes. Leave the intercept unpenalized."""
    # Solve the centered, augmented least-squares system directly. Forming
    # X.T @ X squares its condition number and amplifies rounding errors.
    center = states.mean(0)
    target = labels.mean()
    penalty = RIDGE**0.5 * torch.eye(WIDTH, dtype=DTYPE, device="cpu")
    design = torch.cat((states - center, penalty))
    rhs = torch.cat((labels - target, labels.new_zeros(WIDTH)))
    q, r = torch.linalg.qr(design, mode="reduced")
    w = torch.linalg.solve_triangular(r, (q.T @ rhs)[:, None], upper=True).squeeze(1)
    return Probe(w, target - center @ w)


@dataclass(frozen=True)
class Fitted:
    controller: Controller
    readers: dict
    diagnostics: dict


def fit(train, probe_train, seed):
    """Fit on two training partitions. No held-out signals enter this function."""
    _check_fixture(train, TRAIN_WORLDS)
    _check_fixture(probe_train, FITS, FIT_WORLDS)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = Controller()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.03)
    x = train.flatten(0, 1)[:, :END]
    y = (_targets(-1, len(train)) + 1) / 2
    for _ in range(36):
        optimizer.zero_grad()
        final = model(x)[:, -1]
        loss = nn.functional.binary_cross_entropy_with_logits(model.head(final).squeeze(-1), y)
        loss.backward()
        optimizer.step()
    model.requires_grad_(False).eval()
    train_scores = model.head(model(x)[:, -1]).squeeze(-1)
    diagnostics = {
        "controller_train": {
            "n": len(train_scores),
            "strict_second": int((train_scores.sign() == _targets(-1, len(train))).sum()),
            "ties": int((train_scores == 0).sum()),
        },
        "shuffle_agreement": [],
    }
    diagnostics["controller_train"]["accuracy"] = diagnostics["controller_train"][
        "strict_second"
    ] / len(train_scores)

    readers = {name: {tap: [] for tap in TAPS} for name in ("probe", "shuffled")}
    for i, batch in enumerate(probe_train):
        states = model(batch.flatten(0, 1))
        first = _targets(-2, len(batch))
        perm = np.random.default_rng([seed, 1, i]).permutation(len(first))
        shuffled = first[perm]
        matches = int((first == shuffled).sum())
        diagnostics["shuffle_agreement"].append(
            {"fit": i, "matches": matches, "n": len(first), "fraction": matches / len(first)}
        )
        for name, labels in (("probe", first), ("shuffled", shuffled)):
            for tap in TAPS:
                readers[name][tap].append(ridge(states[:, END - 1 + tap], labels))
    return Fitted(model, readers, diagnostics)


def controls(signals, tap):
    """Analytic baselines know the pulse-response relation. No fitted weights."""
    observed = signals[:, : END + tap]
    evidence = observed[..., 0] * observed[..., 1]
    age = torch.arange(END + tap - 1, -1, -1, dtype=DTYPE, device="cpu")
    return {"sum": evidence.sum(1) / END, "recency": (evidence * DECAY**age).sum(1) / END}


def directions(probe):
    """Choose one matched perpendicular direction without labels or test data."""
    norm = torch.linalg.vector_norm(probe.weights)
    if not torch.isfinite(norm) or norm == 0:
        raise ValueError("projection requires a finite, nonzero direction")
    unit = probe.weights / norm
    axis = torch.zeros_like(unit)
    axis[unit.abs().argmin()] = 1
    orthogonal = axis - (axis @ unit) * unit
    return unit, orthogonal / torch.linalg.vector_norm(orthogonal)


def intervention(state, probe, head, threshold):
    """Immediate readout alignment only. Both linear shifts are constant.

    The perpendicular step is matched on length. It may affect the head.
    """
    before = probe(state)
    choices = [decide(v, threshold) for v in before.tolist()]
    logits = head(state).squeeze(-1)
    along, matched = directions(probe)
    head_weights = head.weight.flatten()
    head_norm = head_weights.norm()
    cosine = float((along @ head_weights) / head_norm) if head_norm > 0 else None
    results = []
    for mode, step in (("zero", 0 * along), ("along", 0.25 * along), ("matched", 0.25 * matched)):
        after = probe(state + step)
        updated = head(state + step).squeeze(-1)
        results.append(
            {
                "mode": mode,
                "norm": step.norm().item(),
                "observations": len(state),
                "head_probe_cosine": cosine,
                "expected_probe_shift": (step @ probe.weights).item(),
                "expected_head_shift": (step @ head_weights).item(),
                "mean_probe_shift": (after - before).mean().item(),
                "mean_head_shift": (updated - logits).mean().item(),
                "probe_switches": sum(
                    decide(v, threshold) != old
                    for v, old in zip(after.tolist(), choices, strict=True)
                ),
                "head_switches": int((updated.sign() != logits.sign()).sum()),
            }
        )
    return results


def _aggregate(scores, threshold):
    """Each element is a distinct fit on the same held-out worlds."""
    n = len(scores[0]) // len(KEYS)
    rows = (
        (world, fit_id, zip(KEYS, values, strict=True))
        for fit_id, tensor in enumerate(scores)
        for world, values in enumerate(tensor.reshape(n, len(KEYS)).tolist())
    )
    return summarize(rows, worlds=n, fits=len(scores), threshold=threshold)


@torch.no_grad()
def measure(fitted, test, threshold=0.0, intervene=False):
    """Cross training taps with measurement taps without refitting at test time."""
    finite(threshold)
    _check_fixture(test, TEST_WORLDS)
    x = test.flatten(0, 1)
    states = fitted.controller(x)
    cells = []
    baselines = []
    controller = []
    for tap in TAPS:
        state = states[:, END - 1 + tap]
        logits = fitted.controller.head(state).squeeze(-1)
        if not torch.isfinite(logits).all():
            raise ValueError("nonfinite controller scores")
        if tap == 2:
            head_scores = logits[: len(KEYS)].tolist()
        truth = _targets(-1, len(test))
        controller.append(
            {
                "tap": tap,
                "n": len(logits),
                "ties": int((logits == 0).sum()),
                "strict_second": int((logits.sign() == truth).sum()),
            }
        )
        for name, values in controls(x, tap).items():
            baselines.append({"reader": name, "test_tap": tap, **_aggregate([values], threshold)})
        for name, probes in fitted.readers.items():
            for fit_tap, bank in probes.items():
                scores = [probe(state) for probe in bank]
                if name == "probe" and fit_tap == 0 and tap == 2:
                    example_scores = scores[0][: len(KEYS)].tolist()
                cells.append(
                    {
                        "reader": name,
                        "fit_tap": fit_tap,
                        "test_tap": tap,
                        **_aggregate(scores, threshold),
                    }
                )

    # A preselected example. Keep the display completely outside inference.
    probe = fitted.readers["probe"][0][0]
    state = states[:, END - 1 + 2]
    story = octet(zip(KEYS, example_scores, strict=True), threshold)
    for i, key in enumerate(KEYS):
        story["stories"][key].update(
            signals=test[0, i, : END + 2].tolist(),
            head_score=head_scores[i],
            head_choice=decide(head_scores[i], 0),
        )
    return {
        "fit_diagnostics": fitted.diagnostics,
        "controller": controller,
        "readouts": cells,
        "controls": baselines,
        "example": {"world": 0, "fit": 0, "fit_tap": 0, "test_tap": 2, **story},
        "intervention": intervention(state, probe, fitted.controller.head, threshold)
        if intervene
        else None,
    }


def run(seed=211, threshold=0.0, intervene=False):
    """Run a new educational exercise locally. Return a JSON-compatible record."""
    finite(threshold)
    train, probe_train, test = generate(seed)
    fitted = fit(train, probe_train, seed)
    return {
        "schema_version": 1,
        "version": version("furhud-ai"),
        "seed": seed,
        "threshold": threshold,
        "design": {
            "device": "cpu",
            "inputs": ["pulse", "response", "strength"],
            "units": {
                "tap": "steps after the second packet",
                "score": "unitless, specific to each reader",
                "accuracy": "fraction",
                "credit2": "half points",
                "change_minus_repeat_pp": "percentage points",
            },
            "taps": list(TAPS),
            "controller_fits": 1,
            "controller_training_tap": 0,
            "controller_worlds": TRAIN_WORLDS,
            "probe_worlds_per_fit": FIT_WORLDS,
            "probe_fits": FITS,
            "test_worlds": TEST_WORLDS,
            "stories_per_world": len(KEYS),
            "ridge": RIDGE,
            "decay": DECAY,
            "positive": "A",
            "controller_target": "second",
            "probe_target": "first",
            "signal_stream": [seed, 0],
            "controller_seed": seed,
            "shuffle_streams": [[seed, 1, i] for i in range(FITS)],
        },
        **measure(fitted, test, threshold, intervene),
    }
