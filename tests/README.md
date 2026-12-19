[العربية](README.ar.md) · [Home](../README.md)

# What the tests check

From the activated environment at the project root run the following command.

```sh
python -m unittest discover -s tests -v
```

[Reader tests](test_readers.py) compare all 11 variants before and after 1 optimizer step on the public examples and their reversed options. The reference scores came from the original implementations with seeds 17 and 211. No private weights or items were used to generate them. We require identical choice text, absolute tolerance 0.00001 and relative tolerance 0. A deliberate substitution of row softmax for alternating normalization must break the numerical check.

Floating-point differences after AdamW exceeded that tolerance across platforms. The original code therefore produced separate references for [macOS ARM64](reference.json), [Linux ARM64](reference-linux.json) and [Linux x86_64](reference-x86.json). The Linux x86_64 reference came from emulation. Native x86_64 results may differ. Even on a listed platform, CPU instructions and numerical libraries can affect the scores. Keep the tolerance fixed and report discrepancies. Never regenerate expected values from the code you are testing.

On other OS and CPU combinations, the suite skips exactly three checks that need these files (the reference comparison and the two deliberate model changes). A run with these skips leaves agreement with the historical implementation unverified. A missing file on a listed platform remains an error.

All 11 variants score the same story with سلمى and سَلْمَى. Local mention IDs stay fixed while the character input and scores change. The tests compare each row alone and in a mixed batch with longer sentences, questions and words. They check the same predicted choice and score agreement within the tolerance above. For each of the nine event readers a temporary intervention replaces one slot address per example. The test checks that padding receives no mass, other addresses stay fixed, scores change and the next ordinary call restores the original scores. Both sequential T variants reject this intervention because they lack event slots. These checks cover selected inputs and do not establish linguistic validity or general robustness to diacritics.

Tests also cover a deliberately wrong answer, ties, corrupt scores, missing IDs, duplicate spellings, marks, protocol mismatches, family completeness and checkpoint round trips. A passing run includes the documented mistakes on the paired stories.

The [training test](test_training.py) checks batch order, padding, AdamW settings and the loss derivative at the logits across 8 updates for A and AS. The [reader suite](test_readers.py) also checks an altered GS and predictions attributed to the wrong variant or weights. Scoring needs no retraining.

The training tests check identical weights with implicit and explicit defaults. For an alternative rate they verify both the value passed to AdamW and a changed model digest.
