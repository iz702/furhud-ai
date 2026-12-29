[العربية](README.ar.md) · [Installation](../README.md)

# Follow a name, then vary a training rate

Run from the root. All outputs below describe a local CPU run. Use the command to obtain your own results.

```sh
python -I -m furhud_ai.cpu furhud_ai.ship --interactive
python -I -m furhud_ai.cpu furhud_ai.ship --variant AS --seed 211 --json
python -I -m furhud_ai.cpu furhud_ai.ship --port 1 --shift -1
```

The [scene](../examples/ships.json) has three ships. Match the port to its docking sentence, then trace the alias to a definition. The lexical control uses token overlap or a direct match and abstains on unresolved ties. The untrained neural reader must select an option. Here are all AS decisions at the default shift +1.

| Port | Intact | Cut | Redirect | Direct |
|---|---|---|---|---|
| عدن | النجمة | اللؤلؤة | اللؤلؤة | المرجانة |
| جدة | اللؤلؤة | اللؤلؤة | اللؤلؤة | المرجانة |
| دبي | اللؤلؤة | اللؤلؤة | النجمة | المرجانة |

On this run AS chose اللؤلؤة in seven of the nine non-direct displays. It matched the printed story in two of three intact cases and one of three direct cases. Redirection changed two choices. Both agreed with the redirected edge, but the Aden answer also coincided with the cut choice. Only Dubai followed the new edge and departed from the common cut choice. Jeddah did not follow its new edge. These are three examples sharing one template. They do not estimate how reliably the reader follows edges.

The lexical answers in port order are النجمة, اللؤلؤة, المرجانة in all three answerable conditions. Cutting replaces the aliases with unrelated names and the control abstains. Redirection edits internal equality IDs in the docking sentences with the same visible text. The direct condition prints ship names instead of aliases. Transition masses are conditional on starting in the queried sentence. Some mass goes to other destinations. A changed answer shows sensitivity in this example. An unchanged choice may conceal a score change.

For Jeddah, compare `cases[1][0]` and `cases[1][2]` in the second command’s JSON. Read `scores` in `item.choices` order. The `changed` flag compares the selected name with the original choice. Compute the gap between the top two scores separately. See the [rerouting code](../src/furhud_ai/ship.py).

## Train from scratch

```sh
python -I -m furhud_ai.cpu furhud_ai.rates --seed 0 --json > rates.json
python scripts/check_rates.py rates.json --sensitivity
```

The [six runs](rates.md) compare endpoint accuracy after six updates each. All six reached 36/36 on one paired start. These items share templates. The optional calculation for [Paper III](../docs/en/lineage.md) uses only the mathematical decision rule. It cannot recompute the 28 comparisons without historical data.

## Try English input

```sh
mkdir -p runs
python -I -m furhud_ai.cpu furhud_ai train ii AS runs/lang.npz examples/ii-train.jsonl --epochs 1
python -I -m furhud_ai.cpu furhud_ai predict ii AS runs/lang.npz examples/english.jsonl runs/lang.jsonl
cat runs/lang.jsonl
```

The model trained on Arabic. Three English rows test the input format and a controlled swap. They cannot establish cross-language transfer. Use fresh output names on a second run.

## Two rules in two packets · 0.2.0

```sh
python -I -m furhud_ai.experience_order --seed 211 --language en
```

Excerpt from an earlier macOS ARM64 teaching run. The controller sees generated numerical triples. For `XY-AC` its head correctly picked C as the second rule. The probe also picked C and missed the first rule A. The final three lines cover eight worlds and three fits per world.

```text
Synthetic signals for teaching only.
seed=211  world=0  fit=0  tap=+0→+2
second=C  head=-4.213034586175372  choice=C
> XY-AC  first=A  score=-1.296934948525715  choice=C  0/2  miss
+0  repeat=94.79%  change=93.75%  4/4=18/24  covered=7/8
+2  repeat=100.00%  change=0.00%  4/4=0/24  covered=0/8
+4  repeat=50.00%  change=21.88%  4/4=0/24  covered=0/8
```

In this run at +2 the probe fitted at +0 got every repeat right and every change wrong. This pattern need not carry over to another seed or to language. Change the seed and inspect the complete time matrix with controls using the [measurement guide](../docs/en/experience-order.md). Precise scores may vary with the CPU.
