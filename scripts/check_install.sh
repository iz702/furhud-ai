#!/bin/sh
# Run from the repository root in an activated, fresh Python 3.12 virtual environment.
set -eu

python -I - <<'PY'
import sys
if sys.version_info[:2] != (3, 12) or sys.prefix == sys.base_prefix:
    sys.exit("Activate a fresh Python 3.12 virtual environment before installing.")
PY

python -I -m pip install --only-binary=:all: --require-hashes -r requirements-cpu.txt
python -I -m pip install --no-deps --no-build-isolation .
python -I -m pip check

python -I -m unittest discover -s tests -v
python -I -m furhud_ai demo
python -I -m furhud_ai.ship
python -I -m furhud_ai.rates

# Test the English input format with newly trained toy weights. No accuracy claim.
work=$(python -I -c 'import tempfile; print(tempfile.mkdtemp())')
trap 'rm -f "$work/model.npz" "$work/predictions.jsonl"; rmdir "$work"' 0
python -I -m furhud_ai train ii AS "$work/model.npz" examples/ii-train.jsonl --epochs 1
python -I -m furhud_ai predict ii AS "$work/model.npz" examples/english.jsonl "$work/predictions.jsonl"
python -I - "$work/predictions.jsonl" <<'PY'
import sys
from furhud_ai.records import read

questions = read("examples/english.jsonl")
answers = read(sys.argv[1])
for row, output in zip(questions, answers, strict=True):
    if output["id"] != row["id"] or output["prediction"] not in row["choices"]:
        sys.exit("Unexpected prediction on English input")
    print(row["id"], row["question"], output["prediction"])
PY
