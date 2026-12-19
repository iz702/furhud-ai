"""Public JSON Lines interface. Answers are strings, never option positions."""

import argparse
import hashlib
import json
import math
import re
from collections import defaultdict
from pathlib import Path

from .config import RATES
from .ii import data as three
from .structure import data as two

ENCODERS = {"structure": two, "ii": three}
PUBLIC = {"id", "context", "question", "choices"}
MAX_BYTES = 8 * 1024**2
MAX_RECORD = 64 * 1024
MAX_ROWS = 4096


def terminal(text):
    """Keep printable Arabic and diacritics. Escape control and directional characters."""
    return "".join(c if c.isprintable() else json.dumps(c)[1:-1] for c in text)


class SafeParser(argparse.ArgumentParser):
    def error(self, message):
        super().error(terminal(str(message)))


def unique_fields(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON field {key}")
        result[key] = value
    return result


def parse_record(raw):
    if len(raw) > MAX_RECORD:
        raise ValueError("JSON record exceeds 64 KiB")
    try:
        return json.loads(raw.decode("utf-8"), object_pairs_hook=unique_fields)
    except RecursionError as exc:
        raise ValueError("JSON nesting too deep") from exc


def read(path):
    rows = []
    total = 0
    with Path(path).open("rb") as file:
        while raw := file.readline(MAX_RECORD + 1):
            total += len(raw)
            if total > MAX_BYTES or len(raw) > MAX_RECORD:
                raise ValueError("JSONL exceeds 8 MiB or a line exceeds 64 KiB")
            if raw.strip():
                if len(rows) >= MAX_ROWS:
                    raise ValueError("input exceeds 4096 rows")
                rows.append(parse_record(raw))
    return rows


def write(path, records):
    with Path(path).open("x", encoding="utf-8") as file:
        for record in records:
            print(json.dumps(record, ensure_ascii=False, allow_nan=False), file=file)


def index(rows):
    by_id = {}
    for row in rows:
        if len(by_id) >= MAX_ROWS:
            raise ValueError("input exceeds 4096 rows")
        key = row.get("id") if isinstance(row, dict) else None
        if not isinstance(key, str) or not key.strip() or key in by_id:
            raise ValueError("each row needs a unique nonempty string id")
        by_id[key] = row
    if not by_id:
        raise ValueError("empty input")
    return by_id


def check_shape(shape, count, size, batch_size):
    """Bound padded arrays, not just individual input lengths."""
    s, w, q, length = shape
    active = min(size, batch_size)
    tokens = s * w + q + count
    chars = ((s + 1) * max(w, q) + count) * length
    if size * tokens * length > 4_194_304:
        raise ValueError("padded corpus too large. Reduce input size or split the data")
    if active * tokens**2 > 1_048_576 or active * chars > 262_144:
        raise ValueError("batch too large. Reduce batch size or shorten the input")


def validate(branch, rows, train=False, *, batch_size=None):
    if branch not in ENCODERS:
        raise ValueError("unknown protocol")
    if batch_size is not None and (type(batch_size) is not int or batch_size < 1):
        raise ValueError("batch size must be a positive integer")
    data = ENCODERS[branch]
    total = 0
    for i, row in enumerate(index(rows).values()):
        if set(row) != (PUBLIC | {"gold"} if train else PUBLIC):
            raise ValueError("unexpected fields or missing input")
        if not all(isinstance(row[k], str) for k in ("context", "question")):
            raise ValueError("expected text")
        opts = row["choices"]
        if not isinstance(opts, list) or not all(isinstance(x, str) for x in opts):
            raise ValueError("choices must be a list of strings")
        count = 2 if branch == "structure" else 3
        if len(opts) != count:
            raise ValueError(f"{branch} requires {count} choices")
        if train and row["gold"] not in opts:
            raise ValueError("gold must be an exact choice")
        fields = (row["id"], row["context"], row["question"], *opts)
        if sum(map(len, fields)) > MAX_RECORD:
            raise ValueError("text fields exceed 64 KiB")
        size = sum(len(text.encode("utf-8")) for text in fields)
        total += size
        if size > MAX_RECORD or total > MAX_BYTES:
            raise ValueError("text exceeds 64 KiB per item or 8 MiB in total")
        story, question, _ = data.fields(row)
        if len(story) > 64 or max(map(len, (*story, question))) > 128:
            raise ValueError("sentence or word position exceeds capacity")
        longest = 0
        for part in (*story, question, opts):
            for word in part:
                if len(word) > 96 or (width := len(data.code(word))) > 96:
                    raise ValueError("encoded word exceeds capacity")
                longest = max(longest, width)
        if batch_size is not None:
            # Training pads globally. Prediction pads each consecutive batch independently.
            if i == 0 or (not train and i % batch_size == 0):
                s, w, q, length = data.MIN_SHAPE
                first = i
            s, w = max(s, len(story)), max(w, max(map(len, story)))
            q, length = max(q, len(question)), max(length, longest)
            check_shape((s, w, q, length), count, i - first + 1, batch_size)
        names = {data.base(w) for sentence in story for w in sentence}
        ids = {data.base(x) for x in opts}
        if (
            len(ids) != len(opts)
            or "" in ids
            or not ids <= names
            or any(data.words(x) != (x,) for x in opts)
        ):
            raise ValueError("use distinct single tokens present in the story after mark removal")


def fingerprint(branch, row, variant, digest):
    payload = json.dumps(
        [branch, row, variant, digest], sort_keys=True, ensure_ascii=False, separators=(",", ":")
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def grade(branch, questions, predictions, key, *, variant, expected_state=None):
    """Check joins, score order, and choice identity before counting hits."""
    validate(branch, questions)
    if variant not in RATES[branch]:
        raise ValueError("invalid model for this protocol")
    pred, refs = index(predictions), index(key)
    digest = next(iter(pred.values())).get("state_sha256")
    if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
        raise ValueError("invalid state digest")
    if expected_state is not None and digest != expected_state:
        raise ValueError("unexpected weight digest")
    if pred.keys() != refs.keys() or pred.keys() != index(questions).keys():
        raise ValueError("missing or extra id")
    hits, ties, families = [], 0, defaultdict(list)
    for q in questions:
        uid = q["id"]
        p, ref = pred[uid], refs[uid]
        opts = q["choices"]
        if (
            set(p)
            != {"id", "choices", "scores", "prediction", "input_sha256", "variant", "state_sha256"}
            or p["choices"] != opts
        ):
            raise ValueError("choice order or prediction format changed")
        if p["variant"] != variant or p["state_sha256"] != digest:
            raise ValueError("different model or mixed weights")
        if p["input_sha256"] != fingerprint(branch, q, variant, digest):
            raise ValueError("stale prediction")
        z = p["scores"]
        if (
            not isinstance(z, list)
            or len(z) != len(opts)
            or not all(
                type(v) in (float, int) and abs(v) <= 3.403e38 and math.isfinite(v) for v in z
            )
        ):
            raise ValueError("invalid scores")
        top = max(z)
        ties += z.count(top) > 1
        if p["prediction"] != opts[z.index(top)]:
            raise ValueError("prediction disagrees with scores")
        if set(ref) not in ({"id", "gold"}, {"id", "gold", "family"}) or ref["gold"] not in opts:
            raise ValueError("invalid key")
        hits.append(ref["gold"] == p["prediction"])
        if "family" in ref:
            if not isinstance(ref["family"], str) or not ref["family"].strip():
                raise ValueError("invalid family")
            families[ref["family"]].append(hits[-1])
    result = dict(correct=sum(hits), questions=len(hits), ties=ties)
    if families:
        size = 48 if branch == "structure" else 10
        if len(families) * size != len(hits) or any(
            len(group) != size for group in families.values()
        ):
            raise ValueError(f"provide complete families of {size} scored items")
        result.update(mastered=sum(map(all, families.values())), families=len(families))
    return result
