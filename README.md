<p align="center">
  <a href="https://furhud.mishhar.com/?lang=en">
    <img src="assets/brand/furhud-v0.2.0.jpg" alt="FURHUD AI v0.2.0 — Open-source Arabic NLP, with a sailing ship beneath a compass" width="320">
  </a>
</p>

[العربية](README.ar.md) · [Project card](https://furhud.mishhar.com/?lang=en) · [Experiments](experiments/README.md) · [Scientific vision](docs/en/scientific-vision.md) · [Cite](CITATION.cff)

# FURHUD AI | فُرْهُد

Archived software **v0.2.0** and the related preprint

[![FURHUD AI v0.2.0 DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25755677.svg)](https://doi.org/10.5281/zenodo.25755677) [![Preprint DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25415125.svg)](https://doi.org/10.5281/zenodo.25415125)

**Can a reader change its answer when a link between names moves but the printed story stays the same?** FURHUD AI lets you trace scores and choices in short Arabic stories and compare them with lexical matching. Two CPU readers expose eleven variants.

**Version 0.2.0.** The `ship`, `demo`, `rates`, training, prediction and scoring commands have been available since v0.1.0. Version 0.2.0 adds an [experience order exercise](docs/en/experience-order.md) with numerical signals and a separate model.

## Try a ship and its second name

> للسفينة النجمة اسم آخر هو نورا. رست نورا في ميناء عدن.
>
> أي سفينة رست في ميناء عدن؟

Start in the local source root with CPython 3.12 and a POSIX shell. The [dependency lock](requirements-cpu.txt) targets macOS ARM64 and Linux ARM64/x86_64. Installation downloads and checks the CPU wheels. The examples then run offline without an account or API key.

**CPU requirements for v0.2.0.** Use the native interpreter and the hash lock below. Linux ARM64 selects PyTorch 2.16.0+cpu for a matrix multiplication issue. Linux x86_64 retains 2.15.0+cpu and macOS arm64 retains 2.15.0. Linux requires glibc 2.28 or later. The arm64 alias still requires a compatible aarch64 wheel tag and matching reference tests. A passing run on a host without the affected kernel only establishes compatibility there. Stop on any skipped test. The distribution contains teaching examples only.


**Reproducible CPU run.** Use `sh scripts/check_install.sh` from the source root in a fresh native Python 3.12 environment. The H reader on Linux ARM64 keeps four interleaved accumulators for its 64-channel LayerNorm on the affected CPU path, using the single locked PyTorch 2.16 wheel and native backward. On macOS 15 arm64 use `python -I -m furhud_ai.cpu MODULE ...` for the whole run, including independent reference calculations. The launcher orders dense float32 matrix products by inner index with double intermediates and a float32 accumulator. It is slower. In Python, wrap the whole calculation in `with execution():` after `from furhud_ai.cpu import execution`. Importing the package alone does not activate this mode. Running the test suite directly without the launcher on macOS 15 can still fail the historical structure T comparison. Other supported hosts use ordinary matrix products. No reference, threshold or CPU thread setting is changed.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -I -m pip install --only-binary=:all: --require-hashes -r requirements-cpu.txt
python -I -m pip install --no-build-isolation --no-deps .
python -I -m furhud_ai.cpu furhud_ai.ship
```

**Check the installation.** Keep each release in a separate environment. After installing, run `python -I -m pip check` and `python -I -m furhud_ai.cpu unittest discover -s tests -v`. Expect 64 tests with no skips. Save failed runs with your Python version, OS, CPU architecture and dependency versions. Keep the numerical references unchanged.

The example tests four conditions in each of three ports. Add `--interactive` to choose a port. In our run with seed 211, redirecting a link changed the untrained AS reader’s answer for Aden from النجمة to اللؤلؤة. The lexical control still chose النجمة. In Jeddah the reader kept its choice. Inspect the scores too. [See the results for every port](experiments/README.md).

## Swap two sensor packets in version 0.2.0

After installation run the exercise from any directory. Rule A copies a pulse’s sign and rule C flips it. Can the probe identify the first rule when you exchange the packets?

```sh
python -I -m furhud_ai.experience_order --interactive --language en
python -I -m furhud_ai.experience_order --seed 211 --json
```

Enter `XY`, `AC` and `0` on separate lines. Choose `YX` and `CA` to swap intact packets, or `AA` or `CC` to repeat a rule. Try a different threshold such as `0.25`. Enter `q` to finish. The controller’s head predicts the second rule. A separate probe tries to read the first from a single state. Either can succeed while the other fails.

**Compatibility.** The core modules passed all 64 tests in earlier hosted checks on Ubuntu 24.04 (ARM64 and x86_64) and macOS 15 (ARM64). On macOS 15 the launcher was required. Direct execution passed 63 of 64. No independent affected Linux host demonstrated the SME fix. [Test details](tests/README.md)

[Quick start](QUICKSTART.md) · [Measurement guide](docs/en/experience-order.md) · [Version notes](RELEASE_NOTES.md) · [Roadmap](docs/en/roadmap.md)

## Train and compare

Return to the source root for the examples and checks.

```sh
python -I -m furhud_ai.cpu furhud_ai demo
python -I -m furhud_ai.cpu furhud_ai.rates --seed 0 --json > rates.json
python scripts/check_rates.py rates.json
python -I -m furhud_ai.cpu unittest discover -s tests -v
```

| Reader | Task | Mechanisms to compare |
|---|---|---|
| Structure | Two choices | A, general memory G, sequential T, fixed mixing U, contextual link I, within-sentence H |
| II | Three choices | AS and AR, general memory G and GS, sequential T |

Character features retain vowel marks. A separate local identifier can connect matching spellings after removing marks. AS alternates row and column normalization of the mixing matrix, while AR uses rows. G provides a comparison within the same implementation. [Model guide](docs/en/guide.md) · [Train, save, predict and score](examples/README.md) · [Six-run tutorial](experiments/rates.md)

The related study found smaller descriptive differences when learning rates were matched. None of its 28 planned comparisons resolved under the original rule. This leaves both superiority and equivalence open. [Study and naming history](docs/en/lineage.md) · [Separate earlier experiments](docs/en/results.md)

## Reading the `demo` output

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

In AS, AR and G, a transition between sentences requires a shared spelling ID even before training. [What does the reader see?](docs/en/lineage.md)

## Reuse and scrutiny

The teaching items and tiny training runs are new. Historical weights, test banks, keys and restricted data are excluded. This package cannot regenerate the paper's tables. Future work could test matched vocalization, paraphrases and transfer beyond fixed templates. Contributions that expose shortcuts or document failed replications are welcome. OpenAI Codex developed implementation details, generated teaching items, wrote code, ran experiments and prepared analyses, tests and documentation. Claude Fable 5.2 reviewed supplied snapshots automatically. That review covered earlier snapshots. It did not assess the current release tree.

### What to cite

- For runs with [FURHUD AI v0.2.0](https://doi.org/10.5281/zenodo.25755677), cite the software using [CITATION.cff](CITATION.cff) and include the exact Git commit, input data, reader, seed, learning rate and platform. For the earlier release, cite the [v0.1.0 archive](https://doi.org/10.5281/zenodo.25417446).
- For the comparison of AS, AR and G at two learning rates, cite the [author preprint](https://doi.org/10.5281/zenodo.25415125). The [experiment guide](docs/en/lineage.md) explains how those models relate to the II family and which observations the tutorial leaves out.

The [Apache-2.0 license](LICENSE) covers this source distribution. The preprint and external materials have separate terms.

[Founder and author](https://orcid.org/0009-0001-5492-1003) · [Contribute](CONTRIBUTING.md) · [Security](SECURITY.md) · [Dependencies](THIRD_PARTY.md) · [Changes](CHANGELOG.md)
