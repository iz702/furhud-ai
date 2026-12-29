[العربية](../ar/experience-order.md) · [Install](../../QUICKSTART.md) · [Source](../../src/furhud_ai/experience_order/) · [Tests](../../tests/test_experience_order.py)

# Which sensor rule appeared first?

A sensor emits a pulse and reports a response. Rule A copies the sign. Rule C flips it. Each packet contains three observations. On a run with seed 211, packet X starts with `(-1, -1, 0.671875)` and packet Y with `(-1, +1, 0.171875)`. In this example X follows A and Y follows C. What should the first answer be if you swap the intact packets?

```sh
python -I -m furhud_ai.experience_order --language en
python -I -m furhud_ai.experience_order --interactive --language en
python -I -m furhud_ai.experience_order --seed 211 --json
python -I -m furhud_ai.experience_order --threshold 0.25 --intervene --language en
```

Try `XY` and `AC` first. Then try `YX` and `CA`. Changing both fields moves the rule together with its packet. Keeping `AC` while reversing the order reassigns the rules. Choose `AA` or `CC` for a repeat. Enter a finite threshold or press Return for the last value. An invalid value repeats the same prompt. Enter `q` or send end of input at any prompt to finish. The screen selects a story in a precomputed octet and reclassifies all eight saved scores. Threshold exploration is descriptive. It cannot provide an independent validation estimate.

**Order** here means the position of evidence inside a single story. Swapping the packets makes the GRU encounter the other three observations first. The training material and update schedule stay fixed. Scheduling batches would change which training examples contribute to each optimizer step.

## What each component receives

| Component | Available signal | Training objective |
|---|---|---|
| CPU GRU and its head | Prefix of numerical triples (pulse, response, strength) | Second rule at the last pulse |
| Linear probe | One 12-dimensional GRU state per story at one time | First rule, on separate training packets |
| Shuffled control | Same kind of state, separate fitted weights | Permuted first-rule targets |
| Sum and recency controls | Observed pulse and response signs with a known multiplication rule | No fitting |
| Display and scorer | Keys, correct identities and saved scores | No fitting or feedback |

The GRU starts at zero for every story. It receives no packet names, order codes, labels, position in the batch or printed text. The response is legitimate evidence about the rule. Changing the rule changes that response. Four further observations carry zero pulse and response with independent nuisance strengths shared across all eight stories of a world. Here `+0` ends at pulse six. The other taps follow two and four further observations. The head keeps its zero cut.

The CLI uses one CPU thread. NumPy's generator uses `[seed, 0]` for signals. Three bytes encode each packet’s signs and strengths. Sampling packet codes without replacement prevents reuse across partitions. PyTorch uses `seed` for GRU and head initialization. Full-batch Adam takes 36 steps at 0.03 on 32 worlds of eight stories. Only the second-rule loss trains the controller. After freezing it, each of three fits uses 12 new worlds. Ridge regression targets +1 for A and −1 for C, with penalty 0.05 on the slopes and an unpenalized intercept. The shuffled control permutes the same balanced labels with `[seed, 1, fit_index]` and holds the permutation fixed across taps.

We center the states and targets, add penalty rows and solve the probe by reduced QR. The two means determine the intercept. The last digits of the coefficients can differ from the earlier normal-equation solution.

The same eight held-out worlds are used throughout measurement. For each probe type, each of three fit times is crossed with each of three test times. A row of that matrix uses fixed weights. Comparing two diagonal cells compares different probes. Neither the cut nor the weights are selected by performance on those eight worlds.

```python
from furhud_ai.experience_order import generate, fit, measure

train, probe_train, test = generate(211)
frozen = fit(train, probe_train, seed=211)
result = measure(frozen, test, threshold=0.0)
print(result["controller"][0])
```

Use the batches returned by `generate` in their original order. They are numerical teaching fixtures with the key order defined in [metrics.py](../../src/furhud_ai/experience_order/metrics.py). For custom scores, `octet` takes keyed pairs in any order and rejects missing, duplicate and unknown keys.

### What is new in the test split?

There are only eight possible sign patterns for a packet of three pulses. The same pattern may occur many times across splits. Sampling prevents reuse of an entire pulse-and-strength packet. Most of the novelty comes from strengths. This is a within-template check.

One run fits **one controller**. The three fits are new probe training sets on that frozen controller. Its training sequences stop at +0. The GRU and head have never trained on the neutral continuation, so +2 and +4 test extrapolation for them even when a probe was fitted at that later time. `fit_diagnostics.controller_train` gives strict in-sample performance on the second rule. `fit_diagnostics.shuffle_agreement` reports the realized overlap between true and permuted labels for each probe fit. Balance does not guarantee exactly half agreement.

The default 211 reuses the seed of the public three-choice tutorial. The first indexed test world and probe fit give a fixed display example. We chose the first later tap (+2) to illustrate applying one probe at another time. Small dimensions, budgets, penalty, decay and edit size are teaching choices. They carry no optimality claim.

## Count the decisions

Every world combines two packet orders (`XY`, `YX`) with four ordered pairs of rules (`AA`, `AC`, `CA`, `CC`). A score above the cut selects A, below selects C, and exact equality gives half credit to one story. A tie always fails a strict decision. Scores have different scales across controls. A common numerical cut does not calibrate those scales.

* Within the four changed-rule stories, compare `XY-AC` with `YX-CA` and `YX-AC` with `XY-CA`. Each pair exchanges intact packets. For **order**, both A-first scores must strictly beat their own C-first counterparts.
* **Separation** requires the lower A-first score to exceed the higher C-first score. Some open interval of thresholds then works. A fixed cut achieves **4/4** only when it lies strictly inside that interval.
* Each fitted cell has 8 worlds × 3 fits = 24 quartet attempts. Coverage counts worlds passing at least once. Frequency bin `k` counts worlds with exactly `k` successes, including zero. The deterministic controls each get one attempt per world. They sum pulse × response divided by six, with optional weighting by `0.75 ** age`, counting the neutral tail in age.
* For **accuracy**, repeats and changes each supply four individual stories per octet. Each fitted cell has 96 judgments per group. The difference is change minus repeat in percentage points. Stories share materials and fits share test worlds. They cannot be treated as independent samples. One success need not repeat.

At a zero cut, these analytic baselines are **identities** for every seed and tap. The sum ties all changes and gets every repeat right, giving 75% overall with half credit. Exponential recency follows the second packet, scoring 50% overall. Neither orders the swaps correctly. As a validation check only, an oracle that can inspect the first three pulse-response products directly must get 8/8. It is absent from the model comparisons.

### A four-score example

Take `XY-AC`, `YX-CA`, `XY-CA`, `YX-AC` in that order. Their first rules are `A,C,C,A`. Higher scores must favor A. For inputs where higher scores favor C, negate **both the scores and the threshold** first. Strict success at a fixed threshold `t` requires

```text
max(s2, s3) < t < min(s1, s4)
```

With teaching scores `(6, 2, 3, 5)` both pairs are ordered. A zero cut selects A four times. A cut of 3 ties the third story and fails strict success. A cut of 4 gets all four right. With `(3, 2, 4, 5)` both pairs are still ordered but no common cut works. The evaluator needs the key to diagnose separation. At prediction time [decide](../../src/furhud_ai/experience_order/metrics.py) takes one score and a preset threshold without the key. [Boundary tests](../../tests/test_order_contract.py)

## Immediate linear alignment

`--intervene` uses fit zero at +0, evaluated at +2. It applies the same edit to every held-out state, independent of the correct answer. Along the unit slope vector the displacement is 0.25. For the matched edit we project the least-aligned coordinate axis perpendicular to the slope and normalize it to length 0.25. A third edit has zero length. Output includes the two mean score changes and decision-switch counts, including switches to or from ties. No edit propagates into later states. For **both** linear outputs the score shift is constant across stories, exactly the dot product of the corresponding weights with the displacement. `expected_probe_shift` and `expected_head_shift` give those products alongside the measured means. `head_probe_cosine` gives the cosine of the two slopes (null for a zero head slope). The matched edit is just one of many perpendicular directions. It can affect the controller head. Switch counts also depend on how close scores were to their cuts. This is immediate linear alignment, with no evidence of a downstream memory effect or improved decisions.

## Machine-readable results

`--json` writes one object. Keep `schema_version`, package `version`, `seed`, `threshold` and `design`. Read `design.units` for units. Taps count steps after the second packet. Scores are dimensionless and specific to each reader. `controller` counts strict second-rule decisions. `readouts` and `controls` report the first rule. Under `accuracy` each proportion equals `credit2 / (2 * n)`. `change_minus_repeat_pp` uses percentage points. `ordered` and `separable` use `octets` as denominator. `quartets` contains `attempts`, `successes`, `per_world`, `frequency`, `covered`, `once` and `repeated`. `example` holds the first world's eight stories from fit zero, +0 to +2. `intervention` is null unless requested in a noninteractive run. The two display languages use the same numerical inputs.

The experiment is small, synthetic and self-contained. It cannot assess Arabic comprehension or reproduce a research benchmark. To see the existing Arabic reader process text, run [the ship example](../../experiments/README.md) from the source directory.
