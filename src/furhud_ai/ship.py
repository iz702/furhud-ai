"""Inspect a three-choice reader at initialization on new, public Arabic examples.

Run `python -m furhud_ai.ship --interactive` from the repository root.
A link edit changes equality IDs only. The lexical control sees the printed text.
"""

import json
from pathlib import Path

import torch

from .engine import SEEDS, initialize
from .ii import data
from .records import MAX_RECORD, SafeParser, parse_record, terminal, validate

MODES = {
    "intact": "الربط بالاسم الآخر",
    "cut": "قطع الرابط بتبديل الأسماء في جمل الرسو",
    "redirect": "تغيير الروابط الداخلية مع ثبات النص",
    "direct": "ذكر اسم السفينة مباشرة في جملة الرسو",
}
VARIANTS = ("AS", "AR", "G")


def read_scene(path):
    """Line up ships, aliases, ports and unrelated names by index."""
    with Path(path).open("rb") as file:
        scene = parse_record(file.read(MAX_RECORD + 1))
    if not isinstance(scene, dict) or set(scene) != {"ships", "aliases", "ports", "unlinked"}:
        raise ValueError("expected ships, aliases, ports and unlinked")
    seen = set(data.words("للسفينة اسم آخر هو رست في ميناء أي سفينة"))
    for column in scene.values():
        if not isinstance(column, list) or len(column) != 3:
            raise ValueError("each field must list three tokens")
        for token in column:
            if not isinstance(token, str) or len(token) > 96 or data.words(token) != (token,):
                raise ValueError("use one word per name")
            word = data.base(token)
            if not word or word in seen or len(data.code(token)) > 96:
                raise ValueError("use short, distinct names that do not overlap template words")
            seen.add(word)
    return scene


def example(scene, port, mode):
    """Generate the printed item without a target, using zero-based port indices."""
    if mode not in MODES or port not in range(3):
        raise ValueError("unknown mode or port")
    ships, aliases, ports = scene["ships"], scene["aliases"], scene["ports"]
    labels = {"cut": scene["unlinked"], "direct": ships}.get(mode, aliases)
    definitions = [f"للسفينة {s} اسم آخر هو {a}." for s, a in zip(ships, aliases, strict=True)]
    facts = [f"رست {a} في ميناء {p}." for a, p in zip(labels, ports, strict=True)]
    return {
        "id": f"ship-{port}",
        "context": " ".join(definitions + facts),
        "question": f"أي سفينة رست في ميناء {ports[port]}؟",
        "choices": ships[1:] + ships[:1],
    }


def lexical(row):
    """Maximum question overlap, then direct match or maximum shared words. Abstain on ties."""
    context, question, options = data.fields(row)
    q = set(map(data.base, question))
    sets = [set(map(data.base, line)) for line in context]
    overlaps = [len(line & q) for line in sets]
    if not max(overlaps) or overlaps.count(max(overlaps)) != 1:
        return None
    anchor = sets[overlaps.index(max(overlaps))]
    scores = []
    for option in options:
        name = data.base(option)
        bridge = max(len(line & anchor) for line in sets if name in line)
        scores.append((name in anchor, bridge))
    best = max(scores)
    if best == (False, 0) or scores.count(best) != 1:
        return None
    return options[scores.index(best)]


def reroute(batch, shift):
    """Cycle only the three alias occurrences in the docking statements.

    The encoder still sees the original characters. Each alias occurs once in
    the definitions and once in the facts, never in the choices or query.
    Rotating the fact IDs preserves degrees and changes only the spelling links.
    """
    if shift not in (-1, 1):
        raise ValueError("use a shift of -1 or 1")
    ids = batch["context_id"].clone()
    fact_ids = ids[:, 3:6, 1]
    if not torch.equal(ids[:, :3, 5], fact_ids):
        raise ValueError("expected intact alias pairs")
    fact_ids.copy_(fact_ids.roll(-shift, dims=1))
    return dict(batch, context_id=ids)


@torch.inference_mode()
def run(model, scene, port, shift=1):
    """Evaluate every mode with one set of weights. Return raw logits and routing mass."""
    if model.protocol != "ii" or model.variant not in VARIANTS:
        raise ValueError("expected the three-choice AS, AR or G reader")
    model.eval()
    results = []
    for mode in MODES:
        row = example(scene, port, mode)
        validate("ii", [row])
        batch = data.Corpus([row]).batch([0])
        if mode == "redirect":
            batch = reroute(batch, shift)
        logits, state = model(batch, return_state=True)
        if not torch.isfinite(logits).all():
            raise ValueError("nonfinite scores")
        scores = logits[0].tolist()
        predicted = row["choices"][scores.index(max(scores))]
        # Conditional on starting in the queried docking sentence. Other
        # destinations (including self) explain why this need not sum to one.
        mass = state["transition"][0, 3 + port, :3].sum(-1).tolist()
        results.append(
            {
                "mode": mode,
                "item": row,
                "lexical": lexical(row),
                "scores": scores,
                "prediction": predicted,
                "tie": scores.count(max(scores)) > 1,
                "changed": bool(results) and predicted != results[0]["prediction"],
                "transition_to_definitions": dict(zip(scene["ships"], mass, strict=True)),
            }
        )
    return results


def display(results):
    item = results[0]["item"]
    print("\n" + terminal(f"{item['question']}   ·   " + " | ".join(item["choices"])))
    for n, result in enumerate(results, 1):
        change = "تغيّر الاختيار" if result["changed"] else "بقي الاختيار نفسه"
        print(f"\n{n}. {MODES[result['mode']]}")
        print(terminal(result["item"]["context"]))
        if result["lexical"] is None:
            print("لا تعيّن المطابقة اللفظية جوابًا وحيدًا من الخيارات.")
        else:
            print(terminal(f"اختارت المطابقة اللفظية «{result['lexical']}»."))
        print(
            terminal(f"اختار النموذج «{result['prediction']}».") + (f" ({change})" if n > 1 else "")
        )
        if result["tie"]:
            print("تساوت أعلى الدرجات فاختير أولها.")
        print("درجات الاختيارات")
        print(
            " | ".join(
                f"{terminal(k)} {v:.4f}"
                for k, v in zip(item["choices"], result["scores"], strict=True)
            )
        )
        print("نسب الانتقال إلى جمل التعريف عند البدء من جملة الرسو المطلوبة")
        links = result["transition_to_definitions"]
        print(" | ".join(f"{terminal(k)} {v:.2%}" for k, v in links.items()))


def main():
    parser = SafeParser(prog="python -m furhud_ai.ship", description=__doc__)
    parser.add_argument("--scene", type=Path, default=Path("examples/ships.json"))
    parser.add_argument("--variant", choices=VARIANTS, default="AS")
    parser.add_argument("--seed", type=int, default=SEEDS["ii"])
    parser.add_argument("--shift", type=int, choices=(-1, 1), default=1)
    parser.add_argument("--port", type=int, choices=(1, 2, 3), help="default: show all three")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--json", action="store_true")
    mode.add_argument("--interactive", action="store_true")
    args = parser.parse_args()
    if args.interactive and args.port:
        parser.error("choose --port or --interactive")
    torch.set_num_threads(1)
    try:
        scene = read_scene(args.scene)
        model = initialize("ii", args.variant, args.seed)
        ports = [args.port - 1] if args.port else range(3)
        if args.interactive:
            print("اختر ميناءً برقمه")
            for n, port in enumerate(scene["ports"], 1):
                print(n, terminal(port))
            ports = [int(input("> ")) - 1]
        cases = [run(model, scene, i, args.shift) for i in ports]
    except (ValueError, EOFError, OSError) as exc:
        parser.error(str(exc))
    if args.json:
        output = json.dumps(
            {"variant": args.variant, "seed": args.seed, "shift": args.shift, "cases": cases},
            ensure_ascii=False,
            allow_nan=False,
        )
        print(terminal(output))
        return
    print(f"FURHUD AI | فُرْهُد    {args.variant}    seed={args.seed}    shift={args.shift:+d}")
    print("القارئ عند التهيئة، قبل التدريب. نقارن كل وضع بالأول.")
    print("يختار القارئ دائمًا حتى عند انقطاع الدليل. لا تثبت الإصابة فهم العلاقة.")
    print("نعرض نسب الانتقال إلى جمل التعريف فقط، وتذهب النسبة الباقية إلى جمل الرسو.")
    for case in cases:
        display(case)


if __name__ == "__main__":
    main()
