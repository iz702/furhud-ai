"""Public toy inputs only. No expected neural answers or private weights."""

import json
import tempfile
import unittest
from pathlib import Path

import torch

from furhud_ai.engine import SEEDS, initialize, predict, state_sha256
from furhud_ai.ii.data import Corpus
from furhud_ai.ii.models import identity_matrix
from furhud_ai.ship import VARIANTS, example, lexical, read_scene, reroute, run

SCENE = read_scene(Path(__file__).resolve().parents[1] / "examples/ships.json")
torch.set_num_threads(1)


class ShipTests(unittest.TestCase):
    def test_control_uses_visible_words(self):
        for port, ship in enumerate(SCENE["ships"]):
            linked = example(SCENE, port, "intact")
            self.assertEqual(linked, example(SCENE, port, "redirect"))
            self.assertEqual(lexical(linked), ship)
            self.assertEqual(lexical(example(SCENE, port, "direct")), ship)
            self.assertIsNone(lexical(example(SCENE, port, "cut")))
            self.assertIsNone(lexical(dict(linked, question="أي سفينة رست؟")))
            # Rotate facts and candidate order without changing the question.
            facts = linked["context"].split(". ")
            changed = dict(linked, choices=linked["choices"][::-1])
            a, b = SCENE["aliases"][port], SCENE["aliases"][(port + 1) % 3]
            facts[port + 3] = facts[port + 3].replace(a, b)
            changed["context"] = ". ".join(facts)
            self.assertEqual(lexical(changed), SCENE["ships"][(port + 1) % 3])

    def test_redirect_changes_only_the_three_pairs(self):
        original = Corpus([example(SCENE, 0, "intact")]).batch([0])
        ids = original["context_id"].flatten(1)
        for shift in (-1, 1):
            edited = reroute(original, shift)
            for key in original.keys() - {"context_id"}:
                self.assertTrue(torch.equal(original[key], edited[key]))
            new = edited["context_id"].flatten(1)
            initial = identity_matrix(ids, ids)
            after = identity_matrix(new, new)
            self.assertTrue(torch.equal(initial.sum(-1), after.sum(-1)))
            self.assertTrue(torch.equal(initial.sum(-2), after.sum(-2)))
            self.assertEqual((ids != new).sum().item(), 3)
            # Drop and add three undirected pairs, counting both directions.
            self.assertEqual((initial != after).sum().item(), 12)
            for other in ("question_id", "choices_id"):
                lhs = identity_matrix(ids, original[other])
                self.assertTrue(torch.equal(lhs, identity_matrix(new, edited[other])))
        with self.assertRaises(ValueError):
            reroute(original, 0)
        with self.assertRaises(ValueError):
            reroute(Corpus([example(SCENE, 0, "cut")]).batch([0]), 1)

    def test_actual_scores_and_routing(self):
        for variant in VARIANTS:
            model = initialize("ii", variant, SEEDS["ii"])
            digest = state_sha256(model)
            for port in range(3):
                results = run(model, SCENE, port)
                self.assertEqual(
                    [x["mode"] for x in results], ["intact", "cut", "redirect", "direct"]
                )
                for result in results:
                    row = result["item"]
                    if result["mode"] != "redirect":
                        ref = predict("ii", model, [row])[0]
                        self.assertEqual(result["scores"], ref["scores"])
                        self.assertEqual(result["prediction"], ref["prediction"])
                    mass = result["transition_to_definitions"]
                    reached = [k for k, v in mass.items() if v > 0]
                    target = (port + int(result["mode"] == "redirect")) % 3
                    expected = [] if result["mode"] == "cut" else [SCENE["ships"][target]]
                    self.assertEqual(reached, expected)
                self.assertEqual(results[0]["lexical"], results[2]["lexical"])
                self.assertNotEqual(results[0]["scores"], results[2]["scores"])
            self.assertEqual(state_sha256(model), digest)

    def test_labels_must_be_distinct_after_removing_marks(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "scene.json"
            for word in (SCENE["ships"][0] + "َ", "رست", "ميناء عدن", "َ"):
                bad = dict(SCENE, ports=[word, *SCENE["ports"][1:]])
                path.write_text(json.dumps(bad), encoding="utf-8")
                with self.assertRaises(ValueError):
                    read_scene(path)


if __name__ == "__main__":
    unittest.main()
