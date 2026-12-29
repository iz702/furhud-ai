[العربية](CONTRIBUTING.ar.md) · [Home](README.md)

# Working on the readers

Start with the [installation](README.md) in a fresh environment. To develop, install the package in editable mode in the same environment. Run the tests after every reader change.

```sh
python -m pip install --no-build-isolation --no-deps -e .
python -I -m furhud_ai.cpu unittest discover -s tests -v
```

Keep the 2-choice and 3-choice protocols separate. For a change to the encoder or equations include a narrow regression test and explain the expected score differences. Compare identical seeds and examples, retain failures, report ties and separate question accuracy from family success. [Numerical testing](tests/README.md) · [Scientific record](docs/en/results.md)

For a bug report, include the command, platform, package versions, expected and actual output and the smallest synthetic input that reproduces the problem. Remove accounts, paths and private material. See the [security policy](SECURITY.md) for private reporting.

For a proposed change, provide a small patch, tests, results and matching Arabic and English documentation. State the origin and permissions of any new material and disclose generative assistance. Do not include evaluation keys, checkpoints or personal data. Read the [code of conduct](CODE_OF_CONDUCT.md) before contributing.
