[العربية](../ar/lineage.md) · [Home](../../README.md)

# Which experiment does a result belong to?

| Historical label | Current code | What is preserved |
|---|---|---|
| ABJAD AI, `abjad_ai` | FURHUD AI, `furhud_ai` | Project renamed. Install into a fresh environment. |
| Structure / 3H | `structure` | A, G, T, U, I, H. Two choices. |
| ABJAD II | `ii` | AS, AR, G, GS, T. Three choices. |

The distribution `furhud-ai` installs the Python package `furhud_ai` and the console command `furhud-ai`. Version 0.2.0 adds the [`experience_order` module](experience-order.md) with its own controller. AS, AR and G remain in II as in v0.1.0.

The two internal classes named `AbjadModel` retain their source identifiers. Historical variable names and mathematical comparisons have the same meaning. The rename adds no architectural change.

[Earlier experiments](results.md) used different tests and checkpoint selection. Their tables do not describe the following study. The reader implementations are shared research infrastructure. Neither the old archive nor the new tutorial is a substitute for the study's observations.

## Paper III · Learning Rates and Lexical Links in Synthetic Arabic Question Answering

Abdulrahman Kheser Al Zahrani, [author preprint, version 1.0](https://doi.org/10.5281/zenodo.25415125). This link identifies the preprint. No peer-reviewed article is cited here.

The study compares three variants from the II family. In the tutorial, choose `ii AS`, `ii AR` or `ii G`. Specifying the family matters because both families include a model called G. The [v0.1.0 software archive](https://doi.org/10.5281/zenodo.25417446) supplies teaching examples. It omits the study’s weights, test items and answer keys. The model names alone cannot establish which software revision produced the historical results.

The study crossed AS, AR and G with two learning rates and two training link settings at each of 84 paired starts. The 1,008 runs account for 20,160 epochs and 2,399,040 updates. Repeated answers on fixed items do not increase the number of independent starts.

With links enabled during training and evaluation, let M be linked accuracy minus agreement with the original key after the evidence is cut. Cut items do not identify a unique answer. The change R is final M minus initial M. B compares R for AS or AR against R for G at the same rate. A positive gap can mean less loss. The following descriptive gaps use percentage points.

| Change relative to G | Low vs high | Mean of two matched comparisons | High vs low |
|---|---:|---:|---:|
| AS | +4.27 | +1.99 | −0.28 |
| AR | +4.07 | +1.94 | −0.19 |

The mean of the two opposite mixed differences equals the matched mean algebraically. Their half-difference represents about 53% and 52% of the respective low-vs-high gaps using unrounded quantities. This allocation depends on the chosen rates and design. The mean margin fell in all three readers at both rates. G did better on some direct questions. The original decision procedure resolved none of 28 comparisons. Its evidence threshold alone requires an observed absolute B above 41.7513 points even in the most favorable case. This bound does not apply to all metrics.

Before training, link following was already present. Changing only internal links sometimes changed the answer. A lexical shortcut solved the linked items. Composite probes exposed failures. Transfer from vocalized training stories to unvocalized contexts complicates interpretation. Systematic human linguistic validation was not completed. No inference to understanding natural Arabic follows. [Recalculate the sensitivity bound](../../experiments/README.md) independently of the protected data.

### What the reader gets before training

In the default unvocalized Arabic stories, the mark input to the form prior of A, AS and AR is zero. G still receives a word-form signal. Those stories cannot show the benefit of vowel marks. Contrast سلمى and سَلْمَى in the reader tests. In AS, AR and G, a shared spelling ID is required for a transition to a different sentence. The rule exists before training. Which answer the reader selects, and whether it changes under redirection, are empirical questions. A shared word can be irrelevant.
