<p align="center">
  <a href="https://furhud.mishhar.com/?lang=en">
    <img src="assets/brand/furhud-social.png" alt="FURHUD AI | فُرْهُد" width="400">
  </a>
</p>

[العربية](README.ar.md) · [Project card](https://furhud.mishhar.com/?lang=en) · [Experiments](experiments/README.md) · [Scientific vision](docs/en/scientific-vision.md) · [Cite](CITATION.cff)

# FURHUD AI | فُرْهُد

[![Software DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25417446.svg)](https://doi.org/10.5281/zenodo.25417446) [![Preprint DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25415125.svg)](https://doi.org/10.5281/zenodo.25415125)

**When does a correct answer depend on the spelling of a name?** FURHUD AI is a research toolkit for studying how neural readers encode words and connect information across Arabic sentences. Train small models and follow a link. To break it, replace names in the story. To redirect it, change internal connections while leaving every printed word intact.

Two CPU implementations expose eleven variants. The readers choose among words from the story. You can compare them with simple lexical rules, inspect failures and challenge the experimental design. General architectural superiority and independent reasoning remain unproven.

## Try a ship and its second name

> للسفينة النجمة اسم آخر هو نورا. رست نورا في ميناء عدن.
>
> أي سفينة رست في ميناء عدن؟

The full example has three ships and three ports. Run all twelve conditions or choose a port with `--interactive`. From the repository root, use a POSIX shell and CPython 3.12 on macOS ARM64 or Linux ARM64/x86-64. Installation downloads [hash-pinned CPU packages](requirements-cpu.txt). All examples then run locally without credentials.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install --only-binary=:all: --require-hashes -r requirements-cpu.txt
python -m pip install --no-build-isolation --no-deps .
python -m furhud_ai.ship
```

**Check the installation.** Use a separate environment for each version. After installing, run `python -I -m pip check` and `python -I -m unittest discover -s tests -v`. The v0.1.0 suite contains 40 tests. If any test fails or is skipped, save the output with your Python version, OS, CPU architecture and dependency versions before comparing scores. Keep the original numerical references unchanged.

With seed 211, the untrained AS reader in our run changed its answer for Aden from النجمة to اللؤلؤة when we redirected the internal links. The lexical control still chose النجمة. The reader also missed a direct answer. [Inspect every port and the interventions](experiments/README.md).

## Train and compare

```sh
python -m furhud_ai demo
python -m furhud_ai.rates --seed 0 --json > rates.json
python scripts/check_rates.py rates.json
python -m unittest discover -s tests -v
```

| Reader | Task | Mechanisms to compare |
|---|---|---|
| Structure | Two choices | A, general memory G, sequential T, fixed mixing U, contextual link I, within-sentence H |
| II | Three choices | AS and AR, general memory G and GS, sequential T |

Character features retain vowel marks. A separate local identifier can connect matching spellings after removing marks. AS alternates row and column normalization of the mixing matrix, while AR uses rows. G provides a comparison within the same implementation. [Model guide](docs/en/guide.md) · [Train, save, predict and score](examples/README.md) · [Six-run tutorial](experiments/rates.md)

The related study found smaller descriptive differences when learning rates were matched. None of its 28 planned comparisons resolved under the original rule. This leaves both superiority and equivalence open. [Study and naming history](docs/en/lineage.md) · [Separate earlier experiments](docs/en/results.md)

## What the example shows

Each reader trains from scratch on 32 new synthetic questions for 4 epochs. Training and demonstration use the same templates with different names. Training also rotates the options. In the first story Salma sends the letter. In the second, Layla sends it. Hind sits with Salma and Nour sits with Layla in both.

> أرسلت سلمى رسالة إلى ليلى. جلست هند مع سلمى. جلست نور مع ليلى.
>
> أرسلت ليلى رسالة إلى سلمى. جلست هند مع سلمى. جلست نور مع ليلى.
>
> من أرسلت الرسالة؟ من جلست مع المرسلة؟

The direct answers are سلمى then ليلى. The second question requires following the sender to her companion, هند then نور. Both readers picked نور twice. The output below extracts the two summaries and the first missed companion question from each run.

```text
structure/A seed=17 epochs=4
demo-0-1 gold=هند predicted=نور reversed=نور
correct=3/4 pairs=1/2 stable=4/4 ties=0 dash=2/4 fixed=2/4
ii/AS seed=211 epochs=4
demo-0-1 gold=هند predicted=نور reversed=نور
correct=2/4 pairs=0/2 stable=4/4 ties=0 dash=1/4 fixed=1/4
```

`pairs` requires both stories correct for the same question. `stable` counts predictions that kept the same name when the choices were reversed. `fixed` replaces the question with the word سؤال and `dash` with an em dash. Stable errors still count as errors. These tiny related examples cannot estimate generalization. [Inspect or change the examples](examples/README.md) · [Test design](tests/README.md)

The default tutorial stories are unvocalized. The [reader tests](tests/README.md) separately check diacritized words. Reversing the choices checks an implementation property because the scores move with the options, apart from possible ties or numerical drift. It cannot rule out linguistic shortcuts.

### What the reader gets before training

In the default unvocalized Arabic stories, the mark input to the form prior of A, AS and AR is zero. G still receives a word-form signal. Those stories cannot show the benefit of vowel marks. Contrast سلمى and سَلْمَى in the reader tests. In AS, AR and G, a shared spelling ID is required for a transition to a different sentence. The rule exists before training. Which answer the reader selects, and whether it changes under redirection, are empirical questions. A shared word can be irrelevant.

## Reuse and scrutiny

The teaching items and tiny training runs are new. Historical weights, test banks, keys and restricted data are excluded. This release cannot regenerate the paper's tables. Future work could test matched vocalization, paraphrases and transfer beyond fixed templates. Contributions that expose shortcuts or document failed replications are welcome. OpenAI Codex developed implementation details, generated teaching items, wrote code, ran experiments and prepared analyses, tests and documentation. Claude Fable 5.2 reviewed supplied snapshots automatically. These critiques do not constitute peer review.

### What to cite

- For experiments with the [archived software v0.1.0](https://doi.org/10.5281/zenodo.25417446), cite Abdulrahman Kheser Al Zahrani, *FURHUD AI*, using [CITATION.cff](CITATION.cff). If you run a checkout, record its commit as well. Report the input data, reader, seed, learning rate and platform.
- For the comparison of AS, AR and G at two learning rates, cite the [author preprint](https://doi.org/10.5281/zenodo.25415125). The [experiment guide](docs/en/lineage.md) explains how those models relate to the II family and which observations the tutorial leaves out.

The [Apache-2.0 license](LICENSE) covers this source distribution. The preprint and external materials have separate terms.

[Founder and author](https://orcid.org/0009-0001-5492-1003) · [Contribute](CONTRIBUTING.md) · [Security](SECURITY.md) · [Dependencies](THIRD_PARTY.md) · [Changes](CHANGELOG.md)
