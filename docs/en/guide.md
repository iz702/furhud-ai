[العربية](../ar/guide.md) · [Home](../../README.md) · [Results](results.md)

# From an Arabic story to a choice

**For the sequence exercise**, run `python -I -m furhud_ai.experience_order --interactive --language en` after [installation](../../QUICKSTART.md). The [packet guide](experience-order.md) covers seeds, partitions, JSON, generalization across time and optional interventions. The sensor exercise bypasses text processing. The sections below apply to the Arabic readers.

The two readers have separate [Structure](../../src/furhud_ai/structure/models.py) and [II](../../src/furhud_ai/ii/models.py) implementations. Each uses its own `data.py`. The [training code](../../src/furhud_ai/engine.py) selects the matching version. Never exchange their checkpoints or evaluation keys.

```text
context + question + choices
  |-- token characters + positions + marks -> word vectors
  |     -> attention inside each sentence and inside the question
  |-- local spelling IDs (marks removed) -> equality links
  |
  |-- T -> joint attention with choices twice -> source + choice scores
  |
  +-- memory -> slot writes -> mixing -> event addresses
       -> question-guided start -> mention overlap -> transition
       -> exit roles -> source mass on matching choices -> log scores
                                             |
                                  first maximum -> choice text
```

### What the representation keeps

The encoder separates sentences and words without a fitted vocabulary. Arabic-block characters and ASCII have fixed codes. Other characters use an escape code followed by byte codes. Word features combine position-weighted character embeddings, adjacent products, the last character and a sum over Arabic marks. The embedding channel distinguishes marked forms. Local word IDs instead remove Unicode mark categories. They are assigned within a question and are never persistent person identifiers. No automatic spelling correction occurs.

The tested configuration uses width 64, 2 layers, 4 attention heads, 4 slots and a character table of 512 entries. Padding masks prevent empty positions from taking probability mass. In A, marks contribute to competing word analyses and contextual evidence adjusts them. A learned token distribution summarizes the event for a low-rank mixing matrix. A slot has no guaranteed linguistic label. G mixes general writes conditioned on their average. The question influences the starting sentence, intermediate roles, transition and exit. Matching the final source positions to choices produces evidence. A maximum tie selects the first option and is counted.

In Structure, U makes mixing independent of the event, I uses contextual similarity for intermediate mentions, and H prevents crossing sentence boundaries. In II, AR and G use row softmax. AS and GS alternate log normalizations across rows and columns for 16 cycles, ending with columns. This finite procedure can miss the row target. See the [measured residuals](results.md).

The [ship example](../../experiments/README.md) redirects a link while keeping the text fixed. Compare `scores` with `prediction` in its `--json` output. Scores can move and the gap between the top two can shrink while the same option still leads. The [sensor exercise](experience-order.md) uses a separate rule that compares a single score with a threshold.

### Training, prediction and scoring

From the [installed example](../../examples/README.md), follow the [command line](../../src/furhud_ai/__main__.py) into `train`, `predict` and the independent [grade function](../../src/furhud_ai/records.py). One CPU thread runs float32 training. AdamW uses cross-entropy, weight decay 0.01 and batches of at most 128 by default. Structure uses 0.002 for A, U, I, H and 0.0007 for G, T. II uses 0.002 for G, GS and 0.0007 for AS, AR, T. Shuffling uses the seed and epoch, with stream tag 8801 in II. The default seeds 17 and 211 were the first in the respective historical schedules.

**Comparing architectures** requires care because some historical comparisons mix changes in learning rate and architecture. Use `--learning-rate` on both runs to hold the rate fixed as in the [worked example](../../examples/README.md).

The local trainer saves the last epoch. It omits timed stops, optimizer resumption and automatic checkpoint selection. Both archives used 20 epochs and selected the highest development family score, breaking ties by lower loss then earlier epoch. Without the private development and test materials, a new run cannot reconstruct those choices. Additional runs on your own data can use `--epochs`, `--batch-size` and `--seed`. Choose seeds and a validation rule before examining outcomes.

| Operation | Evidence and scope |
|---|---|
| Run the demo | 4 updates on 32 synthetic rows per reader. No archive checkpoint. |
| Recount saved predictions | The [results](results.md) use the archived predictions and keys. Only aggregates are included. |
| Repeat inference | An isolated audit replayed 86400 Structure decisions on the original `test_combo_new` split and 529200 II decisions with original code and verified weights. The packaged models matched the same 86400 and an initial 8960 II decisions (128 per checkpoint). A further run covered all 529200 II decisions with the packaged readers. Both implementations also replayed 86400 additional decisions on the rewired Structure split. No choice or score changed on that CPU. These private replays cannot be run from this package alone. |
| Retrain | Only the new examples were trained here. The original studies were not retrained. [Regression tests](../../tests/README.md) cover initialization and a training step. A separate macOS audit tested all 11 variants on stories of varying lengths over two epochs and 8 updates with batch size 8. Gradients and scores matched the originals on that check. |

### Could the reader ignore the question?

In a separate audit we replaced every question with the same word, سؤال, and kept the story and options. On original `test_combo_new`, best A at seed 17 went from 720/720 to 363/720 compound questions. On `test`, best AS at seed 211 went from 2160/2160 to 635/2160. The latter is below the uniform 1/3 reference. Each result concerns one selected checkpoint and a changed input distribution. It shows sensitivity to the question, without identifying a causal mechanism or ruling out shortcuts. The public demo uses that same word and also retains an earlier control with a constant em dash (U+2014). Its escaped byte encoding includes code 227, which the historical mark table also treats as a mark. This changes the input and does not remove all character features.

After review we extended the check to all 100 selected checkpoints. Here we count correct compound answers across each model's seeds in the [original comparisons](results.md). The first block covers Structure. We kept each story and option list fixed and substituted the word سؤال throughout.

| Reader | Original question | Constant word |
|---|---:|---:|
| A | 3238/3600 | 1819/3600 |
| G | 3600/3600 | 1826/3600 |
| T | 3521/3600 | 1815/3600 |
| U | 3055/3600 | 1800/3600 |
| I | 2126/3600 | 1815/3600 |
| H | 1800/3600 | 1800/3600 |
| II AS | 43194/43200 | 13878/43200 |
| II AR | 43189/43200 | 12585/43200 |
| II G | 43197/43200 | 14702/43200 |
| II GS | 10800/10800 | 3396/10800 |
| II T | 8555/10800 | 3835/10800 |

The first-seed examples above are included in these counts. AS with the constant word ranged from 7 to 1080 hits out of 2160 per seed. H lost 759 correct answers and gained 759 others despite its unchanged total. This exploratory input change neither isolates a causal effect nor assumes uniform guessing.

### Troubleshooting

If installation cannot find a wheel, check the Python version, CPU index and system architecture. If imports fail, activate the environment and reinstall from the root. Existing outputs are protected. Use fresh filenames. Duplicate IDs, hidden labels at prediction time, unsupported lengths or options that only differ by marks are errors. Work with trusted local inputs and numeric checkpoints you produced. Keep batches small for long stories since mention comparisons grow quadratically. See [formats and limits](../../examples/README.md).

<a id="citation"></a>

### Citation

For a local experiment, record **FURHUD AI | فُرْهُد, 0.2.0**, the archive SHA-256, branch, variant, learning rate, seed, command and data. See the [citation file](../../CITATION.cff) for version metadata. Cite the paper separately when discussing its results.

**Input limits.** The inherited escape encoding for characters outside ASCII and the Arabic block can reuse character IDs treated as Arabic marks. Keep inputs in the intended alphabet when testing claims about vocalization. The CLI limits files and padded tensor sizes before model execution. See [security and input budgets](../../SECURITY.md). Keep a private run record with data digest, training command, seed, rate, losses and state digest. A checkpoint alone cannot recover the experiment.
