[العربية](../ar/scientific-vision.md) · [Home](../../README.md) · [Guide](guide.md) · [Results](results.md)

# Scientific Vision

**What does a reader have to connect to answer a question?** Suppose a ship has two names. One sentence gives its alias, another places the alias in a port. A system can pick the ship by following a repeated word. The same correct answer could come from a richer representation of the relation. FURHUD AI explores how to tell those explanations apart.

## Where the questions came from

Our questions draw on features of Arabic writing and on how Arabic scholars organized knowledge and described sentences.

- **Numerical representation of words.** Swapping the last two letters of عَلَم (“flag”) gives عَمَل (“work”). Changing only the diacritics gives عِلْم (“knowledge”). How can a numerical representation preserve both distinctions? When the diacritics are absent, how can a reader use context to interpret علم?
- **Organization of knowledge.** [Al-Khalīl ibn Aḥmad al-Farāhīdī's arrangement of letters in Kitāb al-ʿAyn](https://azhar.eg/details-multi-portal/PgrID/3501/PageID/1480/ArtMID/3500/ArticleID/10171) uses places of articulation. A choice of ordering makes particular relationships easier to retrieve. What might a computational reader retrieve if it could group related forms across different spellings?
- **Relations in a sentence.** [Work on Sībawayhi's Kitāb](https://toc.library.ethz.ch/objects/pdf/z01_978-90-04-17816-8_01.pdf) examines questions including word order and definiteness. A modern experiment can ask whether a reader follows who did what when the words recur in a different arrangement.

These computational questions are our own. Historical scholarship motivates them and supplies no evidence for the performance of a neural architecture.

## What the software actually encodes

In the three-choice engine, [the input code](../../src/furhud_ai/ii/data.py) assigns character identifiers from Unicode and a byte fallback. [The encoder](../../src/furhud_ai/ii/models.py) uses learned character vectors, positions, adjacent characters and diacritics. A separate local identifier lets some readers match words after stripping combining marks. The engine does not explicitly extract roots or morphological patterns.

Try this in a Python interpreter after [installation](../../README.md).

```python
from furhud_ai.ii.data import base

for left, right in [("كَتَبَ", "كُتِبَ"), ("كَاتِب", "مَكْتُوب")]:
    print(left, right, base(left) == base(right))
```

The first pair returns `True`. The active “he wrote” and passive “it was written” collapse to the same spelling in this channel, while the encoder still receives the marks. The second returns `False`. “Writer” and “written” share the Arabic root k–t–b across distinct morphological patterns. A [root-and-pattern analyzer](https://aclanthology.org/2020.lrec-1.473/) would make that type of structure explicit. This check isolates one preprocessing rule. It cannot predict the final answer by itself.

## Evidence and limits

In the [archived Structure results](results.md), the general memory reader passed every question in 300 of 300 family–seed pairs in the original condition and in 150 of 300 after rewiring. The same 60 families recurred under five seeds. The result illustrates sensitivity to the links in that test. The separate [ship example](../../src/furhud_ai/ship.py) lets you redirect internal links while holding the words fixed, inspect behavior before training and compare it with a lexical rule. The example uses its own materials.

Changing a link can reveal what the reader uses. A correct answer alone cannot establish inference, general architectural superiority or understanding of natural Arabic. Comparing behavior at initialization and after training helps distinguish an existing tendency that persists from a behavior that emerges during fitting.

## Questions that remain open

1. **Morphology.** Would explicit roots and patterns improve transfer to unseen words? Include both related words with different meanings and paraphrases with no shared root.
2. **Binding and inference.** Can a reader reach a conclusion absent from the passage verbatim, change it when a premise changes and withhold it when a premise disappears? Compare with direct extraction and lexical matching.
3. **Computational efficiency.** Compare accuracy, runtime and peak memory under matched training budgets and comparable learning-rate searches. Report regressions alongside improvements.
4. **Epistemic independence.** The broader aspiration is to derive and revise conclusions from evidence. A narrow, testable step would be to check a new conclusion against held-out facts and revise it after contradictory evidence. Success on that step would establish only the measured behavior. The present experiments leave the broader aspiration untested.

## Can the controller use what a probe can read?

In the [sensor exercise](experience-order.md), a linear probe tries to read the first rule from a state. The controller's head trains on the second rule. One can succeed while the other fails. Recent evidence and template-specific correlations may help a probe. Success alone cannot establish that the controller uses the information, and failure leaves other representations possible.

The exercise changes the order of evidence within a sequence while holding the training schedule fixed. It leaves AS unchanged and provides no evidence of an AS advantage, independent memory or clinical validity. Displaying numerical signals in Arabic cannot test language comprehension. See the [roadmap](roadmap.md).
