[العربية](SECURITY.ar.md) · [Home](README.md)

# Security and research data

Use a fresh virtual environment and the [pinned CPU wheels](requirements-cpu.txt). Run the examples as a regular user. The readers work offline after installation. Keep your inputs, outputs and checkpoints outside version control.

## Input boundaries

- Use trusted local UTF-8 data. Each JSON Lines file allows up to 8 MiB and 4,096 nonempty records. Each physical line, including its line ending, and the entire ship scene file are limited to 64 KiB. The CLI escapes terminal controls and invisible direction changes when printing the examples and errors. The model still receives the original input.
- The public training and prediction functions check the padded shapes before constructing the corpus tensors. For each batch they allow up to 1,048,576 token pairs and 262,144 encoder character slots. Across the training corpus, the padded arrays for context, questions and choices together allow 4,194,304 character slots per representation. Peak memory and execution time also depend on the model and system. Low-level tensor constructors assume prevalidated inputs.
- If a batch exceeds a limit, lower `--batch-size` or shorten the examples. Training pads globally, so a long outlier can exceed the corpus limit even with batches of one. Changing the data or batch schedule can change training results. Document changes when comparing runs.
- Use numeric checkpoints you produced with this software. The loader rejects Python object arrays and checks the expected fields, shapes, fixed buffers and finite values. These checks do not authenticate a file or make untrusted archives safe.
- Treat predictions and logs as sensitive. Prediction files contain identifiers, choices, scores and unsalted input digests that can confirm guesses about a withheld question. A digest detects accidental mismatches and cannot authenticate origin. Compare it with the training record. Use a private directory with restricted permissions and keep inputs, prediction files, evaluation keys and checkpoints out of public reports.

## Reporting a concern

If the repository offers **Security → Report a vulnerability**, use that private channel. Otherwise, request a private contact from the maintainer without disclosing sensitive details. Include the version, platform, impact and a minimal synthetic example. For a leaked credential, revoke it at its provider first. No response deadline or support period is promised.
