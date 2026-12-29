"""Explore two sensor packets with a CPU GRU and separate linear probes."""

import json

import torch

from ..records import SafeParser
from .experiment import PULSES, run
from .metrics import CASES, ORDERS, finite, octet


def display(example, order, case, threshold, ar):
    """Reclassify saved scores for display. Nothing here enters the networks."""

    def say(en, arabic):
        print(arabic if ar else en)

    saved = example["stories"]
    result = octet(((key, s["score"]) for key, s in saved.items()), threshold)
    selected = f"{order}-{case}"
    row = saved[selected]
    say(
        "Each triple is (pulse, response, strength). A copies and C reverses.",
        "كل ثلاثية هي (النبضة، الاستجابة، الشدة). يحفظ A الإشارة ويعكسها C.",
    )
    print(f"{selected}   threshold={threshold}")
    for i, packet in enumerate(order):
        block = row["signals"][i * PULSES : (i + 1) * PULSES]
        print(f"{packet}  {block}")
    print(" +2 ", row["signals"][2 * PULSES :])
    say(
        "The controller predicts the second rule at zero.",
        "يختار المتحكم القانون الثاني عند عتبة الصفر.",
    )
    print(f"second={row['second']}  head={row['head_score']}  choice={row['head_choice']}")
    say(
        "The probe predicts the first rule. Above the cut gives A, below gives C.",
        "يقرأ الفاحص القانون الأول. ما فوق العتبة يعطي A وما تحتها يعطي C.",
    )
    say(
        "A tie earns half credit individually and fails a strict test.",
        "للتعادل نصف رصيد فردي ويسقط شرط الإصابة الصارمة.",
    )
    reasons = ("خطأ", "تعادل", "إصابة") if ar else ("miss", "tie", "hit")
    for key, item in result["stories"].items():
        credit = item["credit2"]
        marker = ">" if key == selected else " "
        print(
            f"{marker} {key}  first={item['first']}  score={item['score']}  "
            f"choice={item['choice']}  {credit}/2  {reasons[credit]}"
        )
    q = result["quartet"]
    say(
        "Each pair swaps the two intact packets. Only changed rules enter 4/4.",
        "نتبادل الحزمتين كاملتين في كل زوج. تشمل الرباعية حالات اختلاف القانونين فقط.",
    )
    for pair in q["pairs"]:
        print(
            f"{pair['positive']} ↔ {pair['negative']}  "
            f"both={pair['both']}  ordered={pair['ordered']}"
        )
    print(f"4/4={q['four_of_four']}  ordered={q['ordered']}  separable={q['separable']}")
    say(
        "Separation uses the answer key. Only 4/4 tests the chosen cut on all four stories.",
        "الفصل تشخيص بمفتاح الإجابة. يختبر 4/4 العتبة المختارة على الحالات الأربع معًا.",
    )


def interactive(report, ar):
    prompts = (
        ("ترتيب الحزمتين", "القانونان", "العتبة") if ar else ("Packet order", "Rules", "Threshold")
    )

    def ask(label, current, options=()):
        choices = " " + "/".join(options) if options else ""
        while True:
            value = input(f"{label}{choices} [{current}] (q) > ").strip().upper()
            if value == "Q":
                raise EOFError
            if not value:
                return current
            if value in options:
                return value
            if not options:
                try:
                    return finite(float(value))
                except ValueError:
                    pass
            print(
                "اختر قيمًا صحيحة وعتبة محدودة." if ar else "Use a listed option and a finite cut."
            )

    order, case, cut = "XY", "AC", report["threshold"]
    while True:
        try:
            order = ask(prompts[0], order, ORDERS)
            case = ask(prompts[1], case, CASES)
            cut = ask(prompts[2], cut)
        except EOFError:
            return
        display(report["example"], order, case, cut, ar)


def main():
    parser = SafeParser(prog="python -m furhud_ai.experience_order", description=__doc__)
    parser.add_argument(
        "--seed", type=int, default=211, help="integer 0 to 4294967295 (default 211)"
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.0,
        help="finite first-rule cut (default 0). The second-rule head always uses 0",
    )
    parser.add_argument(
        "--language", choices=("ar", "en"), default="ar", help="display language (default ar)"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--json", action="store_true", help="one JSON record on stdout")
    mode.add_argument(
        "--interactive",
        action="store_true",
        help="select XY/YX, AA/AC/CA/CC and a cut on saved scores. Enter keeps a value, q exits",
    )
    parser.add_argument(
        "--intervene",
        action="store_true",
        help="immediate linear readout alignment at +2, no propagation (noninteractive only)",
    )
    args = parser.parse_args()
    if args.interactive and args.intervene:
        parser.error("use --intervene in a fixed-threshold run")
    torch.set_num_threads(1)
    try:
        report = run(args.seed, args.threshold, args.intervene)
    except ValueError as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(report, allow_nan=False, separators=(",", ":")))
        return

    ar = args.language == "ar"
    print("إشارات مصطنعة للتعلّم فقط." if ar else "Synthetic signals for teaching only.")
    print(f"seed={args.seed}  world=0  fit=0  tap=+0→+2")
    if args.interactive:
        interactive(report, ar)
        return
    display(report["example"], "XY", "AC", args.threshold, ar)
    print("جميع العوالم. الفاحص المثبت عند +0" if ar else "All worlds. Probe fitted at +0")
    for cell in report["readouts"]:
        if cell["reader"] == "probe" and cell["fit_tap"] == 0:
            counts = cell["quartets"]
            acc = cell["accuracy"]
            print(
                f"+{cell['test_tap']}  repeat={acc['repeat']['accuracy']:.2%}  "
                f"change={acc['change']['accuracy']:.2%}  "
                f"4/4={counts['successes']}/{counts['attempts']}  "
                f"covered={counts['covered']}/{counts['worlds']}"
            )
    if report["intervention"]:
        print(
            "محاذاة خطية لحظية عند +2. الإزاحتان ثابتتان ولا ينتقل الأثر زمنيًا."
            if ar
            else "Immediate linear alignment at +2. Both shifts are constant. No propagation."
        )
        print(
            "الاتجاه العمودي على الفاحص قد يغيّر قرار المتحكم."
            if ar
            else "The probe-perpendicular direction may affect the head."
        )
        for item in report["intervention"]:
            print(item)


if __name__ == "__main__":
    main()
