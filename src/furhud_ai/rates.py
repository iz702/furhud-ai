"""Small, paired CPU demonstration on new Arabic travel stories."""

import argparse
import json
from itertools import permutations

import torch

from .engine import initialize, predict, state_sha256, train
from .records import grade

# Each group lists travelers, their respective cargoes, and three destinations.
TRAIN = (
    ("سامي خالد بلال", "التمر العسل التين", "حلب مكة تبوك"),
    ("عمر مازن مراد", "القمح البن الأرز", "بريدة دمشق عدن"),
)
EVALUATION = (
    ("أيمن أنس سعيد", "الشاي السكر الملح", "بيروت أبها جدة"),
    ("فارس حسن سعد", "الخوخ العنب التفاح", "صنعاء مسقط بغداد"),
)
READERS = ("AS", "AR", "G")
LOW, HIGH = 0.0007, 0.0020
EPOCHS, BATCH = 2, 12


def stories(groups, split):
    """Enumerate all six bijections from travelers to cities in each group."""
    rows, key = [], []
    for group, fields in enumerate(groups):
        names, cargoes, cities = (field.split() for field in fields)
        loads = [f"حمل {n} {c}." for n, c in zip(names, cargoes, strict=True)]
        for order, travelers in enumerate(permutations(names)):
            routes = dict(zip(travelers, cities, strict=True))
            trips = [f"سافر {n} إلى {city}." for n, city in routes.items()]
            for i, cargo in enumerate(cargoes):
                uid = f"{split}-{group}-{order}-{i}"
                rows.append(
                    {
                        "id": uid,
                        "context": " ".join(loads + trips),
                        "question": f"إلى أين سافر حامل {cargo}؟",
                        "choices": cities.copy(),
                    }
                )
                key.append({"id": uid, "gold": routes[names[i]]})
    return rows, key


def experiment(seed=0):
    """Use one initialization seed and a common minibatch schedule for all six runs."""
    rows, key = stories(TRAIN, "train")
    training = [dict(q, gold=k["gold"]) for q, k in zip(rows, key, strict=True)]
    questions, answers = stories(EVALUATION, "eval")

    def evaluate(model):
        outputs = predict("ii", model, questions)
        result = grade("ii", questions, outputs, answers, variant=model.variant)
        # A secondary diagnostic when several runs get every choice right.
        logits = torch.tensor([p["scores"] for p in outputs], dtype=torch.float64)
        labels = [q["choices"].index(k["gold"]) for q, k in zip(questions, answers, strict=True)]
        result["nll"] = torch.nn.functional.cross_entropy(logits, torch.tensor(labels)).item()
        result["state_sha256"] = state_sha256(model)
        return result

    runs = []
    for reader in READERS:
        before = evaluate(initialize("ii", reader, seed))
        for rate in (LOW, HIGH):
            # train reinitializes for each run. Its epoch shuffles depend only on seed and epoch.
            model, losses = train("ii", reader, seed, training, EPOCHS, BATCH, learning_rate=rate)
            after = evaluate(model)
            runs.append(
                {
                    "reader": reader,
                    "rate": rate,
                    "initial": before,
                    "final": after,
                    "epoch_losses": losses,
                    "change_pp": 100 * (after["correct"] - before["correct"]) / len(questions),
                }
            )
    return {
        "seed": seed,
        "epochs": EPOCHS,
        "batch_size": BATCH,
        "train_questions": len(training),
        "example": questions[0],
        "runs": runs,
        "scope": "One seed, shared template and repeated stories. "
        "NLL is mean evaluation cross-entropy in nats. "
        "No inference of superiority or replication of historical results.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0, help="unsigned 32-bit seed (default 0)")
    parser.add_argument("--json", action="store_true", help="include losses and weight digests")
    args = parser.parse_args()
    if not 0 <= args.seed < 2**32:
        parser.error("--seed must be an unsigned 32-bit integer")
    torch.set_num_threads(1)
    result = experiment(args.seed)
    if args.json:
        print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
        return
    q = result["example"]
    print(q["context"], q["question"], " | ".join(q["choices"]))
    print(f"Seed {args.seed}   Epochs {EPOCHS}   Training questions {result['train_questions']}")
    print("Reader   Rate    Initial   Final   Change(pp)   NLL(start/end)   Ties(start/end)")
    for run in result["runs"]:
        a, b = run["initial"], run["final"]
        print(
            f"{run['reader']:<6}  {run['rate']:.4f}    {a['correct']:2}/{a['questions']}"
            f"    {b['correct']:2}/{b['questions']}    {run['change_pp']:+7.2f}"
            f"      {a['nll']:.4f}/{b['nll']:.4f}      {a['ties']}/{b['ties']}"
        )
    print(result["scope"])


if __name__ == "__main__":
    main()
