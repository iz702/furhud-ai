[العربية](../ar/results.md) · [Home](../../README.md) · [Guide](guide.md)

# What the archived readers got right and wrong

The general memory solved every original Structure family. Changing the links between people cut its family score in half. In FURHUD II, several readers approached the ceiling, yet the proposed numerical constraint failed its precision target.

**Rate caution.** The historical Structure comparison used 0.0020 for A and 0.0007 for G. In II, AS and AR used 0.0007 and G used 0.0020. These comparisons change the reader and the rate together. [Paper III](lineage.md) instead crosses both rates with each of three readers on a separate task.

These are **recounts of archived predictions** on synthetic Arabic stories. We compared the prediction with the reference within each question, matching option text where available and checking the recorded order before recounting hits. Each table uses the checkpoint selected on development data (`best`). The counts do not come from fresh training or the bundled demo. The archive's questions, keys, raw predictions and checkpoints are excluded, so the package alone cannot regenerate these tables.

A family groups related versions of a story. A compound question requires combining a role with a relationship. Each fraction gives successes over attempts. **Family × seed** counts a family once for each training seed. The same families recur across seeds, and the same templates recur across families. These repetitions measure variation in fitting and wording. They add no independent stories.

In the [sequence exercise](experience-order.md), `4/4` refers to the four changed-rule stories in one octet. Its denominator and success criterion differ from those of the families below. See the [separate example run](../../experiments/README.md).

## Structure (3H) · 2 options

The `test_combo_new` split combines held-out configurations with unfamiliar names. Each reader trained on 360 families and faced the same 60 test families under 5 seeds. A family passes only if **all 48 answers** are correct across 12 versions, each with one compound and 3 direct questions. The compound column counts individual answers. The rewired test changes the links between people while keeping the target answers fixed.

| Reader | Original family × seed | Original compound | Rewired family × seed | Rewired compound | Learning rate |
|---|---:|---:|---:|---:|---:|
| A · predicate-conditioned memory | 210/300 | 3238/3600 | 180/300 | 2876/3600 | 0.0020 |
| G · general memory | 300/300 | 3600/3600 | 150/300 | 1800/3600 | 0.0007 |
| T · sequential reader | 243/300 | 3521/3600 | 21/300 | 2399/3600 | 0.0007 |
| U · fixed mixing | 90/300 | 3055/3600 | 60/300 | 2653/3600 | 0.0020 |
| I · contextual link | 0/300 | 2126/3600 | 0/300 | 2132/3600 | 0.0020 |
| H · within-sentence transition | 0/300 | 1800/3600 | 0/300 | 1800/3600 | 0.0020 |

All 1,800 correct compound answers after rewiring G come from its 150 successful family–seed units, each with 12 compound questions. Every other unit scored 0/12. The aggregate 50% conceals an all-or-none pattern.

U, I and H are component checks against A. U uses the same learned mixing matrix for every sentence and redirects the dynamic projection to reading. I replaces intermediate spelling equality with contextual similarity. H prevents transitions to another sentence.

### Why the seed matters

| Seed for A | Original families | Original compound | Rewired families | Rewired compound |
|---|---:|---:|---:|---:|
| 17 | 60/60 | 720/720 | 60/60 | 720/720 |
| 31 | 30/60 | 720/720 | 30/60 | 720/720 |
| 53 | 0/60 | 358/720 | 0/60 | 356/720 |
| 79 | 60/60 | 720/720 | 60/60 | 720/720 |
| 101 | 60/60 | 720/720 | 30/60 | 360/720 |

Each seed has 2160 direct questions, comprising 720 role and 1440 relation questions. At seed 31, A answered every original compound question correctly but missed 180/720 direct role questions. At seed 53, it answered every direct question correctly and completed no family. After rewiring, G still answered every direct question correctly. This separates success on individual facts from success at combining them.

The archive reports the family score difference A minus G with paired 95% intervals. The difference was **−30.0 percentage points** [−68.7, 0.0] originally and **+10.0** [−25.0, +42.7] after rewiring. The original analysis resampled both seeds and families. Both intervals include zero. The change in ordering gives no reliable basis for a general advantage.

## FURHUD II · 3 options

The `test` split has 216 families with held-out combinations and names. The scoring rule changed. A family passes if **all 10 compound answers** are correct. Its 25 direct questions are excluded from this endpoint. Comparing family scores across versions would confound the reader, inputs and metric.

AS and AR use predicate-conditioned memory. GS and G use general memory. AS and GS alternate row and column normalization. AR and G normalize rows only. T is the sequential comparison for this version.

| Primary comparison | Seeds | Family × seed | Compound | Learning rate |
|---|---:|---:|---:|---:|
| AS | 20 | 4317/4320 | 43194/43200 | 0.0007 |
| AR | 20 | 4315/4320 | 43189/43200 | 0.0007 |
| G | 20 | 4318/4320 | 43197/43200 | 0.0020 |

The secondary comparison uses the first 5 shared seeds (211, 223, 227, 229, 233). The corresponding AS, AR and G runs already contribute to the primary table.

| Matched subset | Family × seed | Compound | Learning rate |
|---|---:|---:|---:|
| AS | 1079/1080 | 10798/10800 | 0.0007 |
| AR | 1080/1080 | 10800/10800 | 0.0007 |
| G | 1080/1080 | 10800/10800 | 0.0020 |
| GS | 1080/1080 | 10800/10800 | 0.0020 |
| T | 607/1080 | 8555/10800 | 0.0007 |

Across 20 seeds, the archive reports each family score difference with a marginal 95% interval. AS scored **+0.046 percentage points** [−0.208, +0.347] against AR and **−0.023** [−0.255, +0.162] against G. AS won outright on one seed against each comparator. The protocol required at least 5 points and 15 wins against each, among other conditions. Those thresholds were missed. Scores near the ceiling leave little room for gains and do not establish equivalence.

**A shortcut was possible.** A rule designed around the split passed 216/216 families. In a separate case-mark swap check requiring all 4 compound answers, the rule passed 0/144 families despite 288/576 correct compound answers. AS passed 2875/2880 family × seed cases. The control shows that the main score alone cannot identify the strategy a reader used.

**AS missed the normalization target.** AS runs 16 cycles, normalizing rows first and columns last. The target required 99% of matrices to have every row and column sum within 0.001 of 1. Reaggregating the archived diagnostics gave 3053/75600 passes on development and 6133/151200 on test (4.06%). The largest absolute test row error was 0.06376624. High answer accuracy therefore cannot certify exact matching between slots.

The uncertainty intervals were transcribed from the earlier archives and were not re-estimated here. The underlying run summaries, individual predictions and test keys remain private.
