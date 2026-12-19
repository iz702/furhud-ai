[العربية](README.ar.md) · [Installation](../README.md)

# Follow a name, then vary a training rate

Run from the root. All outputs below describe a local CPU run. Use the command to obtain your own results.

```sh
python -m furhud_ai.ship --interactive
python -m furhud_ai.ship --variant AS --seed 211 --json
python -m furhud_ai.ship --port 1 --shift -1
```

The [scene](../examples/ships.json) has three ships. Match the port to its docking sentence, then trace the alias to a definition. The lexical control uses token overlap or a direct match and abstains on unresolved ties. The untrained neural reader must select an option. Here are all AS decisions at the default shift +1.

| Port | Intact | Cut | Redirect | Direct |
|---|---|---|---|---|
| عدن | النجمة | اللؤلؤة | اللؤلؤة | المرجانة |
| جدة | اللؤلؤة | اللؤلؤة | اللؤلؤة | المرجانة |
| دبي | اللؤلؤة | اللؤلؤة | النجمة | المرجانة |

On this run AS chose اللؤلؤة in seven of the nine non-direct displays. It matched the printed story in two of three intact cases and one of three direct cases. Redirection changed two choices. Both agreed with the redirected edge, but the Aden answer also coincided with the cut choice. Only Dubai followed the new edge and departed from the common cut choice. Jeddah did not follow its new edge. These are three examples sharing one template. They do not estimate how reliably the reader follows edges.

The lexical answers in port order are النجمة, اللؤلؤة, المرجانة in all three answerable conditions. Cutting replaces the aliases with unrelated names and the control abstains. Redirection edits internal equality IDs in the docking sentences with the same visible text. The direct condition prints ship names instead of aliases. Transition masses are conditional on starting in the queried sentence. Some mass goes to other destinations. A changed answer shows sensitivity in this example. An unchanged choice may conceal a score change.

## Train from scratch

```sh
python -m furhud_ai.rates --seed 0 --json > rates.json
python scripts/check_rates.py rates.json --sensitivity
```

The [six runs](rates.md) compare endpoint accuracy after six updates each. All six reached 36/36 on one paired start. These items share templates. The optional calculation for [Paper III](../docs/en/lineage.md) uses only the mathematical decision rule. It cannot recompute the 28 comparisons without historical data.

## Try English input

```sh
mkdir -p runs
python -m furhud_ai train ii AS runs/lang.npz examples/ii-train.jsonl --epochs 1
python -m furhud_ai predict ii AS runs/lang.npz examples/english.jsonl runs/lang.jsonl
cat runs/lang.jsonl
```

The model trained on Arabic. Three English rows test the input format and a controlled swap. They cannot establish cross-language transfer. Use fresh output names on a second run.
