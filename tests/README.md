[العربية](README.ar.md) · [Home](../README.md)

# What the tests check

From the activated environment at the project root run the following command.

```sh
python -m unittest discover -s tests -v
```

[Reader tests](test_readers.py) compare all 11 variants before and after 1 optimizer step on the public examples and their reversed options. The reference scores came from the original implementations with seeds 17 and 211. No private weights or items were used to generate them. We require identical choices. For raw scores against the original implementation on the same host we use absolute tolerance 0.00001 and relative tolerance 0. The final section specifies the additional cross-host checks. A deliberate substitution of row softmax for alternating normalization must break the numerical check.

Floating-point differences after AdamW exceeded that tolerance across platforms. The original code therefore produced separate references for [macOS ARM64](reference.json), [Linux ARM64](reference-linux.json) and [Linux x86_64](reference-x86.json). The Linux x86_64 reference came from emulation. Native x86_64 results may differ. Even on a listed platform, CPU instructions and numerical libraries can affect the scores. Keep the tolerance fixed and report discrepancies. Never regenerate expected values from the code you are testing.

On other OS and CPU combinations, the suite skips exactly three checks that need these files (the reference comparison and the two deliberate model changes). A run with these skips leaves agreement with the historical implementation unverified. A missing file on a listed platform remains an error.

All 11 variants score the same story with سلمى and سَلْمَى. Local mention IDs stay fixed while the character input and scores change. The tests compare each row alone and in a mixed batch with longer sentences, questions and words. They check the same predicted choice and score agreement within the tolerance above. For each of the nine event readers a temporary intervention replaces one slot address per example. The test checks that padding receives no mass, other addresses stay fixed, scores change and the next ordinary call restores the original scores. Both sequential T variants reject this intervention because they lack event slots. These checks cover selected inputs and do not establish linguistic validity or general robustness to diacritics.

Tests also cover a deliberately wrong answer, ties, corrupt scores, missing IDs, duplicate spellings, marks, protocol mismatches, family completeness and checkpoint round trips. A passing run includes the documented mistakes on the paired stories.

The [training test](test_training.py) checks batch order, padding, AdamW settings and the loss derivative at the logits across 8 updates for A and AS. The [reader suite](test_readers.py) also checks an altered GS and predictions attributed to the wrong variant or weights. Scoring needs no retraining.

The training tests check identical weights with implicit and explicit defaults. For an alternative rate they verify both the value passed to AdamW and a changed model digest.

## The sequential reader after one update

A previous Linux x86_64 run passed 37 of 38 test methods. One method failed for T in both protocols after the first AdamW update. The native reader chose the same options as the emulated reference on every tutorial row, but absolute scores differed by up to 0.0003701 across two CPU settings. The original cross-host raw comparison failed. The original files and tolerance are preserved. The comparison protocol below was added after that observation.

[The historical T replay](historical_t.py) is a test-only snapshot. It uses no installed reader code or candidate predictions. It retains the original encoder, attention, identity and scoring operations, with the two equivalent T paths parameterized by choice count. The loader omits unused tensors and private input paths. Both paths use the same public tutorial files, a single batch of 32 items, the original epoch-one permutations, width 64, two layers, four heads and AdamW at 0.0007 with weight decay 0.01. The test verifies the snapshot hash. Record and review any provenance change separately.

- On each supported host, compare the released T reader's **unmodified raw post-step scores** with a separate historical run on that CPU. Require identical choices, absolute tolerance 0.00001 and zero relative tolerance. Check the scalar output bias and its gradient as well. A change to all released scores by the same amount still fails this comparison above tolerance.
- On all three supported platforms, also check both initial T states against the frozen file. For the post-step cross-host comparison only, apply one independently measured bias difference per protocol to the archived vector. The historical CPU replay supplies one bias. The other comes from a separate run of the original source in the original reference environment (x86_64 emulation, Linux ARM64 or Apple silicon) that reproduced every corresponding archived T score exactly. Neither value is fitted to candidate outputs. Preserve the decision. For post-step cross-host gaps apply the propagated bounds below. Report the *unadjusted* maximum difference separately.
- A bias shared by every option cancels in softmax. Its gradient should vanish in exact arithmetic. A tiny residual can matter after an AdamW step. This explains why a change to the numeric comparison needs explicit validation. It does not justify ignoring arbitrary shifts or changing a model result.
- All non-T readers except H on Apple silicon keep their original raw-score checks. The two additional tests challenge the new checks with a single score change, a row shift, a global shift and inconsistent historical biases. There are 40 test methods. Passing the new protocol does not mean that the failed comparison with unadjusted emulated scores has started to pass.

## ARM64 portability and H

After the first x86_64 fix, a public run of commit `174b7a92` failed the original post-step raw check for T on Linux ARM64 (maximum difference 0.000721) and macOS (0.000238 or less). It also failed for H on macOS (0.00001049). The same-host T check had already passed. These discrepancies prompted the following protocol change. The archived matrices and reader code are unchanged.

For T we now use the same two independent comparisons on all three platforms. For H on Apple silicon the [snapshot](historical_t.py) also runs the original event-memory equations with no intervention, seed 17 and a single AdamW step at 0.002. Both initial and updated raw scores must agree with this separate run at 0.00001 absolute tolerance. The test also checks the initial scores against the macOS file directly.

For the additional H comparison across hosts we report the maximum raw deviation from the macOS archive. We require identical choices and compare softmax probabilities to that archive with absolute tolerance 0.00001 and zero relative tolerance. As a separate guard, the largest raw deviation must stay within the largest pre-existing difference between any two of the three archived H matrices at matching positions (about 0.00002360). These cross-host criteria were chosen after observing the failure. They do not establish raw agreement to 0.00001 across machines. The suite also checks that a corrupted same-host reference comparison fails.

## How T score differences propagate

In a public run of `bac856da` the historical T replay on macOS exceeded the previous fixed post-step bound on one bias-adjusted score (0.0000100285). On Linux x86_64 the largest difference between option gaps was 0.000011802, even though each score passed. Both runs passed the comparison against the historical implementation on the same host. We changed the cross-host test after those failures. The old residual and gap outcomes are printed for comparison.

Only for T **after one step across hosts**, each score has an absolute budget of 0.00001 plus half the binary32 spacing of each of the two stored scores. Spacing is measured at each original magnitude before bias adjustment. This is a conservative allowance for rounding the two final outputs. It does not establish what caused the discrepancy. A gap subtracts two scores, so its allowed error is the sum of their budgets by the triangle inequality. This is a looser cross-host criterion and the gap check is a consequence of the individual bounds.

We apply the same rule to the historical replay and to the package, require unchanged choices and check the unadjusted softmax probabilities within 0.00001 (zero relative tolerance). The raw same-host, initialization and other reader checks remain unchanged. No reference file is regenerated.
