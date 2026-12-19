"""Small CPU lab. All paths are explicit or relative to the working directory."""

import json
import zipfile
from pathlib import Path

import torch

from .engine import RATES, SEEDS, load, predict, resolve_rate, save, state_sha256, train
from .records import SafeParser, grade, index, read, terminal, write


def check_pairs(rows, key):
    questions, answers = index(rows), index(key)
    ids = {f"demo-{i}-{j}" for i in (0, 1) for j in (0, 1)}
    if questions.keys() != ids or answers.keys() != ids:
        raise ValueError("the demo requires two stories with two questions each")
    for j in (0, 1):
        a, b = f"demo-0-{j}", f"demo-1-{j}"
        left, right = questions[a], questions[b]
        if (
            left["question"] != right["question"]
            or left["choices"] != right["choices"]
            or answers[a]["gold"] == answers[b]["gold"]
            or left["context"] == right["context"]
            or sorted(left["context"].replace(".", " ").split())
            != sorted(right["context"].replace(".", " ").split())
        ):
            raise ValueError("invalid demo pair")
    for i in (0, 1):
        if questions[f"demo-{i}-0"]["context"] != questions[f"demo-{i}-1"]["context"]:
            raise ValueError("expected one context per story")


def demo(directory):
    for branch, kind in [("structure", "A"), ("ii", "AS")]:
        seed = SEEDS[branch]
        model, _ = train(branch, kind, seed, read(directory / f"{branch}-train.jsonl"))
        rows = read(directory / f"{branch}.jsonl")
        pred = predict(branch, model, rows)
        rev = predict(branch, model, [dict(q, choices=q["choices"][::-1]) for q in rows])
        control_rows = [dict(q, question="—") for q in rows]
        masked = predict(branch, model, control_rows)
        fixed_rows = [dict(q, question="سؤال") for q in rows]
        fixed = predict(branch, model, fixed_rows)
        key = read(directory / f"{branch}-gold.jsonl")
        score = grade(branch, rows, pred, key, variant=kind)
        check_pairs(rows, key)
        gold = {x["id"]: x["gold"] for x in key}
        print(f"{branch}/{kind} seed={seed} epochs=4")
        for q, p, r in zip(rows, pred, rev, strict=True):
            print(terminal(" ".join([q["context"], q["question"], " | ".join(q["choices"])])))
            line = f"{q['id']} gold={gold[q['id']]} predicted={p['prediction']}"
            print(terminal(f"{line} reversed={r['prediction']}"))
        same = sum(p["prediction"] == r["prediction"] for p, r in zip(pred, rev, strict=True))
        hits = {p["id"]: p["prediction"] == gold[p["id"]] for p in pred}
        pairs = sum(hits[f"demo-0-{j}"] and hits[f"demo-1-{j}"] for j in (0, 1))
        control = grade(branch, control_rows, masked, key, variant=kind)
        same_word = grade(branch, fixed_rows, fixed, key, variant=kind)
        print(
            f"correct={score['correct']}/4 pairs={pairs}/2 stable={same}/4 ties={score['ties']} dash={control['correct']}/4 fixed={same_word['correct']}/4"
        )


def main():
    parser = SafeParser(prog="python -m furhud_ai")
    commands = parser.add_subparsers(dest="action", required=True)
    example = commands.add_parser("demo")
    example.add_argument("--examples", type=Path, default=Path("examples"))
    for name in ("train", "predict", "score"):
        sub = commands.add_parser(name)
        sub.add_argument("branch", choices=RATES)
        sub.add_argument("kind")
        if name != "score":
            sub.add_argument("--batch-size", type=int, default=128)
            sub.add_argument("weights", type=Path)
        sub.add_argument("data", type=Path)
        if name == "train":
            sub.add_argument("--seed", type=int)
            sub.add_argument("--epochs", type=int, default=4)
            sub.add_argument(
                "--learning-rate", type=float, help="override this variant's AdamW rate"
            )
        else:
            sub.add_argument("predictions", type=Path)
        if name == "score":
            sub.add_argument("key", type=Path)
            sub.add_argument("--state-sha256", help="require the tensor digest printed by train")
    a = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    try:
        if a.action == "demo":
            demo(a.examples)
            return
        rows = read(a.data)
        if a.action == "train":
            seed = SEEDS[a.branch] if a.seed is None else a.seed
            rate = resolve_rate(a.branch, a.kind, a.learning_rate)
            model, history = train(
                a.branch, a.kind, seed, rows, a.epochs, a.batch_size, learning_rate=rate
            )
            save(a.weights, a.branch, a.kind, model)
            print(
                json.dumps(
                    dict(
                        branch=a.branch,
                        model=a.kind,
                        seed=seed,
                        learning_rate=rate,
                        batch_size=a.batch_size,
                        epochs=a.epochs,
                        loss=history,
                        state_sha256=state_sha256(model),
                    )
                )
            )
        elif a.action == "predict":
            model = load(a.weights, a.branch, a.kind)
            write(a.predictions, predict(a.branch, model, rows, a.batch_size))
        else:
            print(
                json.dumps(
                    grade(
                        a.branch,
                        rows,
                        read(a.predictions),
                        read(a.key),
                        variant=a.kind,
                        expected_state=a.state_sha256,
                    )
                )
            )
    except (ValueError, OverflowError, OSError, zipfile.BadZipFile) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
