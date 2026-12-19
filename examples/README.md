[العربية](README.ar.md) · [Home](../README.md) · [Guide](../docs/en/guide.md)

# Change the story, trace the answer

Use the activated environment at the project root. Compare the [2-choice input](structure.jsonl) and [worked answers](structure-gold.jsonl) with the [3-choice input](ii.jsonl) and [worked answers](ii-gold.jsonl). Each input contains 2 stories, each with a direct and a compound question. These answers apply only to this teaching example. Inspect the new [Structure training set](structure-train.jsonl) and [II training set](ii-train.jsonl).

The following commands train, write scores, then rescore without calling the reader. Choose fresh output filenames when repeating.

```sh
mkdir -p runs
python -m furhud_ai train structure A runs/a.npz examples/structure-train.jsonl
python -m furhud_ai predict structure A runs/a.npz examples/structure.jsonl runs/a.jsonl
python -m furhud_ai score structure A examples/structure.jsonl runs/a.jsonl examples/structure-gold.jsonl
python -m furhud_ai train ii AS runs/as.npz examples/ii-train.jsonl
python -m furhud_ai predict ii AS runs/as.npz examples/ii.jsonl runs/as.jsonl
python -m furhud_ai score ii AS examples/ii.jsonl runs/as.jsonl examples/ii-gold.jsonl
```

The two scoring commands produce these lines.

```text
{"correct": 3, "questions": 4, "ties": 0}
{"correct": 2, "questions": 4, "ties": 0}
```

### Hold the learning rate fixed

In Structure, A defaults to 0.002 and G to 0.0007. Compare both at 0.0007 with the same seed and training data. Each run writes separate weights and reports the actual rate and a digest of the model state. Use the same demonstration items for prediction and scoring.

```sh
for model in A G; do
  python -m furhud_ai train structure "$model" "runs/$model-fixed.npz" examples/structure-train.jsonl --learning-rate 0.0007 --seed 17
  python -m furhud_ai predict structure "$model" "runs/$model-fixed.npz" examples/structure.jsonl "runs/$model-fixed.jsonl"
  python -m furhud_ai score structure "$model" examples/structure.jsonl "runs/$model-fixed.jsonl" examples/structure-gold.jsonl
done
```

This exercise uses one seed. A shared seed does not guarantee identical initial tensors or justify ranking the architectures. For a larger study, cross both readers with each rate, specify seeds and evaluation criteria in advance and retain every run.

### Write a new example

Use one UTF-8 JSON object per line. Prediction requires exactly `id`, `context`, `question` and `choices`. The ID is a unique string. Each option must be a single token found in the story, distinct after mark removal. End sentences with a period. Use at most 64 sentences, 128 words per sentence or question, and 96 encoded positions per token.

For training add `gold`, an exact choice string. For scoring provide a separate file with `id` and `gold`. To count complete families, add `family` to every reference row and provide the complete scoring subset, 48 questions in Structure or 10 compound questions in II. The scorer checks group size. The researcher must verify each question's type and family assignment. A SHA-256 digest binds each prediction to the exact input, branch, variant and weight state. The scorer rejects mixed states. For an independent check, pass `--state-sha256` to `score` with the `state_sha256` printed by `train`. Without that argument, the file supplies its own state identifier. These checks detect accidental mix-ups and provide no signature. Outputs contain the options in order, raw `scores` and the predicted name. Do not mix tasks or edit saved scores.

Try replacing the sender in your own copy. Update the reference independently before prediction. A changed answer is informative only when the story actually changes who fills the role.

### What the reader gets before training

In the default unvocalized Arabic stories, the mark input to the form prior of A, AS and AR is zero. G still receives a word-form signal. Those stories cannot show the benefit of vowel marks. Contrast سلمى and سَلْمَى in the reader tests. In AS, AR and G, a shared spelling ID is required for a transition to a different sentence. The rule exists before training. Which answer the reader selects, and whether it changes under redirection, are empirical questions. A shared word can be irrelevant.
