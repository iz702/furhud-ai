"""Numerical references come from the historical implementations on new examples."""

import hashlib
import json
import platform
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from furhud_ai.__main__ import check_pairs
from furhud_ai.engine import RATES, SEEDS, initialize, load, predict, save, state_sha256, train
from furhud_ai.ii.normalization import canonical
from furhud_ai.records import ENCODERS, fingerprint, grade, read, validate

BASE = Path(__file__).resolve().parents[1]
fixtures = {
    ("Darwin", "arm64"): "reference.json",
    ("Linux", "aarch64"): "reference-linux.json",
    ("Linux", "x86_64"): "reference-x86.json",
}
host = (platform.system(), platform.machine())
fixture = fixtures.get(host)
REFERENCE = (
    json.loads((BASE / "tests" / fixture).read_text(encoding="utf-8")) if fixture else None
)
needs_reference = unittest.skipUnless(
    REFERENCE is not None, f"no original numerical reference for {host}"
)
ATOL = 1e-5
torch.set_num_threads(1)


# Original T replays reproduced every stored score before the final
# bias of each protocol was recorded. No fitted offsets or candidate scores.
ARCHIVE_BIAS = {
    "reference-x86.json": {"structure": 0.044870756566524506, "ii": 0.09338142722845078},
    "reference-linux.json": {"structure": 0.04415299743413925, "ii": 0.09345199912786484},
    "reference.json": {"structure": 0.044870756566524506, "ii": 0.09404972940683365},
}
SNAPSHOT_SHA256 = "7e81a600b56f5bbbc652c732fd5f4ab7764ac029ad15ec51406325d93d4358b3"


def historical_scores(branch, kind="T"):
    """Run the test-only historical snapshot before the candidate update."""
    snapshot = BASE / "tests" / "historical_t.py"
    if (
        hashlib.sha256(snapshot.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        != SNAPSHOT_SHA256
    ):
        raise AssertionError("historical snapshot changed")
    import importlib.util

    spec = importlib.util.spec_from_file_location("historical_t", snapshot)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.replay(branch, kind)


def score_spacing(x):
    """Distance to the next larger magnitude in the original binary32 format."""
    y = x.abs().float()
    if not torch.equal(y.double(), x.abs()) or not torch.isfinite(y).all():
        raise AssertionError("expected finite float32 values")
    step = torch.nextafter(y, torch.full_like(y, torch.inf)).double() - y.double()
    if not torch.isfinite(step).all():
        raise AssertionError("no finite adjacent score")
    return step


def post_step_across_hosts(local, old, delta, label):
    """T only. Compare against an independently measured historical bias offset."""
    if local.shape != old.shape or local.ndim != 2 or not torch.isfinite(torch.tensor(delta)):
        raise AssertionError("unexpected shapes or bias")
    limit = ATOL + (score_spacing(local) + score_spacing(old)) * 0.5
    error = local - old - delta
    gaps = (error[:, :, None] - error[:, None, :]).abs()
    prob = local.softmax(-1)
    ref = old.softmax(-1)
    print(
        f"{label} unadjusted={float((local - old).abs().max()):.10g} "
        f"residual={float(error.abs().max()):.10g} gap={float(gaps.max()):.10g} "
        f"probability={float((prob - ref).abs().max()):.10g} "
        f"prior_residual_and_gap_pass={bool((error.abs() <= ATOL).all() and (gaps <= ATOL).all())}"
    )
    if not torch.equal(local.argmax(-1), old.argmax(-1)):
        raise AssertionError("archived choice changed")
    if not (error.abs() <= limit).all():
        raise AssertionError("cross-host T score outside propagation bound")
    if not (gaps <= limit[:, :, None] + limit[:, None, :]).all():
        raise AssertionError("cross-host T gap outside propagation bound")
    torch.testing.assert_close(prob, ref, rtol=0, atol=ATOL)


def check_archive(branch, historical, archived, source):
    """Guard against drift of the independent reference, with no candidate inputs."""
    for phase in ("initial", "after_step"):
        old = torch.tensor(archived[phase], dtype=torch.float64)
        local = torch.tensor(historical[phase], dtype=torch.float64)
        if old.shape != local.shape or old.shape != (8, 2 if branch == "structure" else 3):
            raise AssertionError("reference shape mismatch")
        if not torch.equal(local.argmax(-1), old.argmax(-1)):
            raise AssertionError("reference choice changed")
        delta = (
            historical["bias"] - ARCHIVE_BIAS[source][branch] if phase == "after_step" else 0.0
        )
        # A single scalar measured from the two historical runs, never
        # fitted to candidate predictions, rows, or differences in scores.
        if phase == "after_step":
            post_step_across_hosts(local, old, delta, f"T {branch} replay")
            continue
        torch.testing.assert_close(local, old, rtol=0, atol=ATOL)
        torch.testing.assert_close(
            local[:, :, None] - local[:, None, :],
            old[:, :, None] - old[:, None, :],
            rtol=0,
            atol=ATOL,
        )


def examples(branch, suffix=""):
    return read(BASE / "examples" / (branch + suffix + ".jsonl"))


def both_orders(rows):
    return rows + [dict(q, id=q["id"] + "-rev", choices=q["choices"][::-1]) for q in rows]


class ReaderTests(unittest.TestCase):
    def compare(self, rows, pred, expected):
        self.assertEqual(len(pred), len(rows))
        self.assertEqual(len(expected), len(rows))
        for q, p, z in zip(rows, pred, expected, strict=True):
            self.assertEqual(p["prediction"], q["choices"][z.index(max(z))])
            torch.testing.assert_close(
                torch.tensor(p["scores"]), torch.tensor(z), rtol=0, atol=ATOL
            )

    @needs_reference
    def test_reference_before_and_after_update(self):
        self.assertEqual(set(REFERENCE), set(RATES))
        for branch, kinds in RATES.items():
            self.assertEqual(set(REFERENCE[branch]), set(kinds))
            rows = both_orders(examples(branch))
            for kind in kinds:
                with self.subTest(branch=branch, kind=kind):
                    historical = historical_scores(branch) if kind == "T" else None
                    before = initialize(branch, kind, SEEDS[branch])
                    ref = REFERENCE[branch][kind]
                    self.compare(rows, predict(branch, before, rows), ref["initial"])
                    after, loss = train(
                        branch, kind, SEEDS[branch], examples(branch, "-train"), epochs=1
                    )
                    self.assertTrue(0 < loss[0] < 100)
                    results = predict(branch, after, rows)
                    if historical is not None:
                        # Strict equality of choice and absolute raw-score agreement
                        # against a separate training path on this CPU. No centering.
                        self.compare(rows, results, historical["after_step"])
                        self.assertAlmostEqual(
                            after.option_read.bias.item(), historical["bias"], delta=ATOL
                        )
                        self.assertAlmostEqual(
                            after.option_read.bias.grad.item(),
                            historical["gradient"],
                            delta=1e-10,
                        )
                    if kind == "T":
                        check_archive(branch, historical, ref, fixture)
                        delta = historical["bias"] - ARCHIVE_BIAS[fixture][branch]
                        raw = torch.tensor([p["scores"] for p in results], dtype=torch.float64)
                        archived = torch.tensor(ref["after_step"], dtype=torch.float64)
                        post_step_across_hosts(raw, archived, delta, f"T {branch} package")
                        print(
                            f"T {branch} archive raw max={float((raw - archived).abs().max()):.10g} "
                            f"historical bias delta={delta:.10g} "
                            f"historical bias gradient={historical['gradient']:.10g} "
                            f"same-host raw max={float((raw - torch.tensor(historical['after_step'], dtype=torch.float64)).abs().max()):.10g}"
                        )
                    elif kind == "H" and host == ("Darwin", "arm64"):
                        # Compare unmodified raw scores to a separately trained frozen H.
                        replay = historical_scores(branch, "H")
                        self.compare(rows, results, replay["after_step"])
                        self.compare(rows, predict(branch, before, rows), replay["initial"])
                        raw = torch.tensor([p["scores"] for p in results], dtype=torch.float64)
                        old = torch.tensor(ref["after_step"], dtype=torch.float64)
                        local = torch.tensor(replay["after_step"], dtype=torch.float64)
                        # Extra cross-host checks. Keep the platform spread and
                        # probability tolerance independent of the tested scores.
                        frozen = torch.tensor(
                            [
                                json.loads((BASE / "tests" / file).read_text(encoding="utf-8"))[
                                    "structure"
                                ]["H"]["after_step"]
                                for file in fixtures.values()
                            ],
                            dtype=torch.float64,
                        )
                        spread = float((frozen.amax(0) - frozen.amin(0)).max())
                        print(
                            f"H archive raw max={float((raw - old).abs().max()):.10g} archived spread={spread:.10g} same-host raw max={float((raw - local).abs().max()):.10g}"
                        )
                        for matrix in (raw, local):
                            self.assertTrue(torch.equal(matrix.argmax(-1), old.argmax(-1)))
                            self.assertLessEqual(float((matrix - old).abs().max()), spread)
                            torch.testing.assert_close(
                                matrix.softmax(-1), old.softmax(-1), rtol=0, atol=ATOL
                            )
                    else:
                        self.compare(rows, results, ref["after_step"])

    def test_replay_detects_score_changes_even_with_unchanged_choice(self):
        for branch, kind in (("structure", "T"), ("ii", "T"), ("structure", "H")):
            rows = both_orders(examples(branch))
            expected = historical_scores(branch, kind)["after_step"]
            for pattern in ("single", "row", "all"):
                with self.subTest(branch=branch, kind=kind, pattern=pattern):
                    simulated = []
                    for i, (q, ref) in enumerate(zip(rows, expected, strict=True)):
                        scores = list(ref)
                        if pattern == "all" or (pattern == "row" and i == 0):
                            scores = [v + 1e-4 for v in scores]
                        if pattern == "single" and i == 0:
                            scores[ref.index(max(ref))] += 1e-4
                        simulated.append(
                            dict(
                                scores=scores, prediction=q["choices"][scores.index(max(scores))]
                            )
                        )
                    with self.assertRaises(AssertionError):
                        self.compare(rows, simulated, expected)

    def test_t_archive_requires_independently_measured_bias(self):
        for source, bias in ARCHIVE_BIAS.items():
            frozen = json.loads((BASE / "tests" / source).read_text(encoding="utf-8"))
            for branch in ("structure", "ii"):
                ref = frozen[branch]["T"]
                fixed = dict(ref, bias=bias[branch])
                check_archive(branch, fixed, ref, source)
                shifted = [[v + 1e-4 for v in row] for row in ref["after_step"]]
                with self.assertRaises(AssertionError):
                    check_archive(branch, dict(fixed, after_step=shifted), ref, source)
                with self.assertRaises(AssertionError):
                    check_archive(branch, dict(fixed, bias=fixed["bias"] + 1e-4), ref, source)

        # Opposite residuals can each pass the scalar bound while their
        # difference exceeds one scalar budget. A large shift must still fail.
        base = torch.tensor([[-2.0, -3.0]], dtype=torch.float64)
        pair = (base + torch.tensor([[0.75 * ATOL, -0.75 * ATOL]])).float().double()
        post_step_across_hosts(pair, base, 0.0, "synthetic allowed gap")
        for changed in (base + 2 * ATOL, base + torch.nan, base + torch.inf, base.flip(-1)):
            with self.assertRaises(AssertionError):
                post_step_across_hosts(changed.float().double(), base, 0.0, "synthetic rejection")

    @needs_reference
    def test_mutated_normalization_is_detected(self):
        rows = both_orders(examples("ii"))
        model = initialize("ii", "AS", 211)
        with patch("furhud_ai.ii.models.canonical", lambda scores, cycles: scores.softmax(-1)):
            mutated = predict("ii", model, rows)
        with self.assertRaises(AssertionError):
            self.compare(rows, mutated, REFERENCE["ii"]["AS"]["initial"])

    def test_normalization_ends_on_columns(self):
        z = torch.tensor([[16.0, 0.0], [8.0, 0.0]])
        torch.testing.assert_close(canonical(z, 0), z.softmax(-1))
        m = canonical(z, 16)
        torch.testing.assert_close(m.sum(0), torch.ones(2))
        self.assertGreater((m.sum(1) - 1).abs().max().item(), 0.001)

    def test_role_pairs_and_reversal(self):
        for branch, kind, expected in [("structure", "A", 3), ("ii", "AS", 2)]:
            rows = examples(branch)
            key = examples(branch, "-gold")
            self.assertEqual([x["gold"] for x in key], ["سلمى", "هند", "ليلى", "نور"])
            for j in (0, 1):
                self.assertEqual(rows[j]["question"], rows[j + 2]["question"])
                self.assertEqual(
                    sorted(rows[j]["context"].replace(".", "").split()),
                    sorted(rows[j + 2]["context"].replace(".", "").split()),
                )
                self.assertNotEqual(key[j]["gold"], key[j + 2]["gold"])
                self.assertEqual(rows[j]["choices"], rows[j + 2]["choices"])
            model, _ = train(branch, kind, SEEDS[branch], examples(branch, "-train"))
            all_rows = both_orders(rows)
            out = predict(branch, model, all_rows)
            self.assertEqual(
                grade(branch, rows, out[:4], key, variant=kind),
                dict(correct=expected, questions=4, ties=0),
            )
            for a, b in zip(out[:4], out[4:], strict=True):
                self.assertEqual(a["prediction"], b["prediction"])
                torch.testing.assert_close(
                    torch.tensor(a["scores"]), torch.tensor(b["scores"][::-1]), rtol=0, atol=ATOL
                )

    def test_marks_change_characters_but_not_local_identity(self):
        for branch, data in ENCODERS.items():
            q = examples(branch)[0]
            a = data.Corpus([q])
            b = data.Corpus([dict(q, context=q["context"].replace("سلمى", "سَلْمَى"))])
            self.assertFalse(torch.equal(a.tensors["context"], b.tensors["context"]))
            self.assertTrue(torch.equal(a.tensors["context_id"], b.tensors["context_id"]))
            self.assertNotIn("answer", a.batch([0]))
            with self.assertRaises(ValueError):
                validate(branch, [dict(q, choices=["سلمى", "سَلْمَى"] + q["choices"][2:])])

    def test_marks_affect_scores_and_batch_padding_preserves_them(self):
        for branch, kinds in RATES.items():
            q = examples(branch)[0]
            marked = {**q, "id": "marked", "context": q["context"].replace("سلمى", "سَلْمَى")}
            longer = {
                **q,
                "id": "longer",
                "context": q["context"]
                + " جلست نور في قاعة المطالعة الكبيرة. فتحت هند كتابًا."
                + " استمعت ليلى إلى الْمُتَحَدِّثَاتِ. سكتت سلمى. توقّف الحديث.",
                "question": "من أرسلت الرسالة إلى ليلى في هذه القصة؟",
            }
            rows = [q, marked, longer]
            # Grow all four padding dimensions, including the character dimension.
            self.assertEqual(ENCODERS[branch].Corpus(rows).shape, (8, 6, 8, 17))
            for kind in kinds:
                with self.subTest(branch=branch, kind=kind):
                    model = initialize(branch, kind, SEEDS[branch])
                    together = predict(branch, model, rows)
                    alone = predict(branch, model, rows, batch_size=1)
                    self.compare(rows, together, [r["scores"] for r in alone])
                    scores = torch.tensor([r["scores"] for r in together])
                    self.assertGreater((scores[0] - scores[1]).abs().max().item(), ATOL)

    @torch.inference_mode()
    def test_slot_intervention_is_local_and_changes_scores(self):
        # Both selected sentences have four words. The fifth position is padding.
        change = {"sentence": [1, 2], "slot": [1, 2], "address": [0, 2, 0, 0, 7]}
        for branch, kinds in RATES.items():
            batch = ENCODERS[branch].Corpus(examples(branch)).batch([0, 1])
            for kind in kinds:
                with self.subTest(branch=branch, kind=kind):
                    model = initialize(branch, kind, SEEDS[branch]).eval()
                    if kind == "T":
                        with self.assertRaises(ValueError):
                            model(batch, patch=change)
                        continue
                    baseline, state = model(batch, return_state=True)
                    expected = state["address"].clone()
                    expected[[0, 1], [1, 2], [1, 2]] = torch.tensor([0.0, 1, 0, 0, 0])
                    altered, patched = model(batch, return_state=True, patch=change)
                    torch.testing.assert_close(patched["address"], expected, rtol=0, atol=ATOL)
                    self.assertTrue(((altered - baseline).abs().amax(dim=1) > ATOL).all())
                    torch.testing.assert_close(model(batch), baseline, rtol=0, atol=ATOL)

    def test_private_fields_and_bad_rows_rejected(self):
        q = examples("ii")[0]
        for rows in (
            [],
            [q, q],
            [dict(q, gold=q["choices"][0])],
            [dict(q, answer=1)],
            [dict(q, choices="xyz")],
            [dict(q, choices=q["choices"][:2])],
            [dict(q, context="")],
            [dict(q, question="??")],
            [dict(q, question="x" * 97)],
            [dict(q, context=q["context"] * 32)],
            [dict(q, choices=["missing"] + q["choices"][1:])],
        ):
            with self.assertRaises(ValueError):
                validate("ii", rows)
        with self.assertRaises(ValueError):
            initialize("structure", "AS", 17)

    def test_control_and_intervention_guards(self):
        for branch, kind in [("structure", "A"), ("ii", "AS")]:
            data = ENCODERS[branch]
            self.assertEqual(set(data.code("—")) & set(data.MARK_IDS), {227})
            self.assertFalse(set(data.code("سؤال")) & set(data.MARK_IDS))
            model = initialize(branch, kind, SEEDS[branch])
            ds = data.Corpus(examples(branch))
            for sentence, slot in [(-1, 0), (0, 4), (4, 1)]:
                with self.assertRaises(ValueError):
                    model(ds.batch([0]), patch=dict(sentence=sentence, slot=slot, address=1.0))
        with self.assertRaises(ValueError):
            canonical(torch.eye(4), -1)

    def test_fixed_buffers(self):
        for name in ("mark_table", "characters"):
            with tempfile.TemporaryDirectory() as d:
                p = Path(d) / "altered.npz"
                model = initialize("ii", "AS", 211)
                with torch.no_grad():
                    if name == "mark_table":
                        model.encoder.mark_table.logical_not_()
                    else:
                        model.encoder.characters.weight[0].fill_(1)
                save(p, "ii", "AS", model)
                with self.assertRaises(ValueError):
                    load(p, "ii", "AS")

    def test_wrong_option_count(self):
        for br, other in (("structure", "ii"), ("ii", "structure")):
            with self.assertRaises(ValueError):
                validate(br, examples(other))
            with self.assertRaises(ValueError):
                validate(br, [dict(examples(br)[0], choices=[])])

    def test_ii_routes(self):
        for label, kind, cycles in (
            ("AS", "A", 16),
            ("AR", "A", 0),
            ("G", "G", 0),
            ("GS", "G", 16),
            ("T", None, None),
        ):
            model = initialize("ii", label, 211)
            self.assertEqual(
                (getattr(model, "kind", None), getattr(model, "cycles", None)), (kind, cycles)
            )

    @needs_reference
    def test_gs_mutation(self):
        model = initialize("ii", "GS", 211)
        model.cycles = 0
        rows = both_orders(examples("ii"))
        with self.assertRaises(AssertionError):
            self.compare(rows, predict("ii", model, rows), REFERENCE["ii"]["GS"]["initial"])

    def test_prediction_origin(self):
        rows = examples("structure")
        key = examples("structure", "-gold")
        model = initialize("structure", "G", 17)
        p = predict("structure", model, rows)
        grade("structure", rows, p, key, variant="G", expected_state=state_sha256(model))
        with self.assertRaises(ValueError):
            grade("structure", rows, p, key, variant="A")
        other = initialize("structure", "G", 31)
        with self.assertRaises(ValueError):
            grade("structure", rows, p, key, variant="G", expected_state=state_sha256(other))
        p[1] = predict("structure", other, rows)[1]
        with self.assertRaises(ValueError):
            grade("structure", rows, p, key, variant="G")

    def test_protocol_mismatch_rejected(self):
        model = initialize("ii", "G", 211)
        with self.assertRaises(ValueError):
            predict("structure", model, examples("structure"))
        with self.assertRaises(ValueError):
            save("unused.npz", "ii", "AS", model)

    def test_checkpoint_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "reader.npz"
            rows = examples("ii")
            model = initialize("ii", "AS", 211)
            save(p, "ii", "AS", model)
            self.assertEqual(predict("ii", model, rows), predict("ii", load(p, "ii", "AS"), rows))
            for branch, kind in [("ii", "AR"), ("structure", "A")]:
                with self.assertRaises(ValueError):
                    load(p, branch, kind)
            with self.assertRaises(FileExistsError):
                save(p, "ii", "AS", model)


class ScoringTests(unittest.TestCase):
    def setUp(self):
        self.q = examples("structure")[0]
        self.k = examples("structure", "-gold")[0]
        self.pred = dict(
            id=self.q["id"],
            variant="A",
            state_sha256="0" * 64,
            input_sha256=fingerprint("structure", self.q, "A", "0" * 64),
            choices=self.q["choices"],
            scores=[1.0, 0.0],
            prediction=self.q["choices"][0],
        )

    def test_wrong_and_tied(self):
        wrong = dict(self.pred, prediction=self.q["choices"][1], scores=[0.0, 1.0])
        self.assertEqual(
            grade("structure", [self.q], [wrong], [self.k], variant="A")["correct"], 0
        )
        tied = dict(self.pred, scores=[1.0, 1.0])
        self.assertEqual(grade("structure", [self.q], [tied], [self.k], variant="A")["ties"], 1)

    def test_corrupted_predictions(self):
        for wrong in [
            dict(self.pred, scores=[0.0, 1.0]),
            dict(self.pred, scores=[float("nan"), 0.0]),
            dict(self.pred, choices=self.q["choices"][::-1]),
            dict(self.pred, id="unknown"),
        ]:
            with self.assertRaises(ValueError):
                grade("structure", [self.q], [wrong], [self.k], variant="A")

    def test_stale_record_and_bad_demo(self):
        changed = dict(self.q, question=self.q["question"] + "!")
        with self.assertRaises(ValueError):
            grade("structure", [changed], [self.pred], [self.k], variant="A")
        wrong = examples("ii", "-gold")
        wrong[0]["gold"] = wrong[2]["gold"]
        with self.assertRaises(ValueError):
            check_pairs(examples("ii"), wrong)
        with self.assertRaises(ValueError):
            check_pairs(examples("ii")[:-1], wrong)

    def test_family_units(self):
        for branch, size in [("structure", 48), ("ii", 10)]:
            q = examples(branch)[0]
            rows = [dict(q, id=str(i)) for i in range(size)]
            key = [dict(id=r["id"], gold=r["choices"][0], family="one") for r in rows]
            out = [
                dict(
                    id=r["id"],
                    variant="G",
                    state_sha256="0" * 64,
                    input_sha256=fingerprint(branch, r, "G", "0" * 64),
                    choices=r["choices"],
                    prediction=r["choices"][0],
                    scores=[1.0] + [0.0] * (len(r["choices"]) - 1),
                )
                for r in rows
            ]
            self.assertEqual(grade(branch, rows, out, key, variant="G")["mastered"], 1)
            key[-1]["gold"] = q["choices"][1]
            score = grade(branch, rows, out, key, variant="G")
            self.assertEqual((score["correct"], score["mastered"]), (size - 1, 0))
            with self.assertRaises(ValueError):
                grade(branch, rows[:-1], out[:-1], key[:-1], variant="G")


if __name__ == "__main__":
    unittest.main()
