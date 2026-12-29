#!/bin/sh
# Run from the repository root in an activated, fresh Python 3.12 virtual environment.
set -eu

python -I - <<'PY'
import platform
import sys
if (sys.platform, platform.machine()) not in {
    ("darwin", "arm64"), ("linux", "aarch64"), ("linux", "arm64"), ("linux", "x86_64")
} or platform.python_implementation() != "CPython" or sys.maxsize < 2**32:
    sys.exit("This CPU lock requires a supported native 64-bit CPython platform.")
if sys.version_info[:2] != (3, 12) or sys.prefix == sys.base_prefix:
    sys.exit("Activate a fresh Python 3.12 virtual environment before installing.")
PY

python -I -m pip install --only-binary=:all: --require-hashes -r requirements-cpu.txt
python -I -m pip install --no-deps --no-build-isolation .
python -I -m pip check
root=$(pwd -P)
(cd "$(python -I -c 'import sys; print(sys.prefix)')" && python -I "$root/scripts/check_import.py")

# Keep the entire program, including independent replays, in the same CPU context.
# On other supported hosts the launcher leaves native arithmetic unchanged.
test_log=$(mktemp)
trap 'rm -f "$test_log"' 0
if ! python -I -m furhud_ai.cpu unittest discover -s tests -v >"$test_log" 2>&1; then
    cat "$test_log" >&2
    exit 1
fi
cat "$test_log"
# An empty suite and a suite with skipped checks both return success in unittest.
if ! grep -Eq '^Ran 64 tests in ' "$test_log" || ! grep -qx 'OK' "$test_log"; then
    echo "Expected exactly 64 successful tests and no skips." >&2
    exit 1
fi
rm -f "$test_log"
trap - 0
python -I -m furhud_ai.cpu furhud_ai demo
python -I -m furhud_ai.cpu furhud_ai.ship
python -I -m furhud_ai.cpu furhud_ai.rates
python -I -m furhud_ai.experience_order --help > /dev/null

work=$(python -I -c 'import tempfile; print(tempfile.mkdtemp())')
trap 'rm -f "$work/model.npz" "$work/predictions.jsonl" "$work/order.json"; rmdir "$work"' 0
python -I -m furhud_ai.experience_order --seed 211 --json > "$work/order.json"
python -I scripts/check_order.py < "$work/order.json"

# Test the English input format with newly trained toy weights. No accuracy claim.
python -I -m furhud_ai.cpu furhud_ai train ii AS "$work/model.npz" examples/ii-train.jsonl --epochs 1
python -I -m furhud_ai.cpu furhud_ai predict ii AS "$work/model.npz" examples/english.jsonl "$work/predictions.jsonl"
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
