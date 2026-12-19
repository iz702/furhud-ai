"""Fixed Unicode character encoding and per-question mention equality. No fitted vocabulary."""

from __future__ import annotations

import re
import unicodedata as ud
from functools import lru_cache

import numpy as np
import torch

MARK_IDS = [c - 0x600 + 1 for c in range(0x600, 0x700) if ud.category(chr(c)).startswith("M")]
# Minimum tensor shape for this experiment. No truncation.
MIN_SHAPE = (5, 5, 4, 16)


@lru_cache(maxsize=16384)
def code(word):
    ids = []
    for c in word:
        point = ord(c)
        if 0x600 <= point < 0x700:
            ids.append(point - 0x600 + 1)
        elif point < 128:
            ids.append(257 + point)
        else:
            ids.append(385)
            ids.extend(1 + b for b in c.encode("utf-8"))
    return tuple(ids)


@lru_cache(maxsize=16384)
def base(word):
    return "".join(c for c in word if not ud.category(c).startswith("M"))


def words(text):
    return tuple(re.findall(r"[^\s.؟?!،,؛;]+", text))


@lru_cache(maxsize=20000)
def tokenize_context(context):
    return tuple(w for s in re.split(r"[.!؟?\n]+", context) if (w := words(s)))


def fields(row):
    c = tokenize_context(row["context"])
    q = words(row["question"])
    choices = tuple(" ".join(words(x)) for x in row["choices"])
    if len(choices) != 2 or not all(choices) or not c or not q:
        raise ValueError("Two choices and nonempty question/context required")
    return c, q, choices


class Corpus:
    def __init__(self, rows, device="cpu"):
        self.rows = rows
        self.ids = [r["id"] for r in rows]
        if len(set(self.ids)) != len(rows):
            raise ValueError("Duplicate question ID")
        values = [fields(r) for r in rows]
        n = len(rows)
        s, w, q, l = MIN_SHAPE
        for cs, qs, opts in values:
            s = max(s, len(cs))
            q = max(q, len(qs))
            w = max(w, max(map(len, cs)))
            l = max(l, max(len(code(t)) for sent in (*cs, qs, opts) for t in sent))
        self.shape = (s, w, q, l)
        if s > 64 or max(w, q) > 128 or l > 96:
            raise ValueError("positional capacity exceeded")
        if any(len({base(x) for x in opts}) != 2 for _, _, opts in values):
            raise ValueError("duplicate choice")
        arrays = {}
        for k, shape in [("context", (n, s, w)), ("question", (n, q)), ("choices", (n, 2))]:
            arrays[k] = np.zeros((*shape, l), dtype=np.int16)
            arrays[k + "_base"] = np.zeros((*shape, l), dtype=np.int16)
            arrays[k + "_id"] = np.zeros(shape, dtype=np.int16)

        @lru_cache(maxsize=8192)
        def encoded(t):
            a = np.zeros(l, dtype=np.int16)
            ids = code(t)
            a[: len(ids)] = ids
            return a

        for i, (cs, qs, opts) in enumerate(values):
            names = sorted({base(t) for z in (*cs, qs, opts) for t in z})
            local = {name: j + 1 for j, name in enumerate(names)}
            for k, seq in [("context", cs), ("question", (qs,)), ("choices", (opts,))]:
                for j, seg in enumerate(seq):
                    loc = (i, j, slice(0, len(seg))) if k == "context" else (i, slice(0, len(seg)))
                    arrays[k][loc] = [encoded(t) for t in seg]
                    arrays[k + "_base"][loc] = [encoded(base(t)) for t in seg]
                    arrays[k + "_id"][loc] = [local[base(t)] for t in seg]
        # Single gather per field. int32 indices supported by Embedding on CPU and Metal.
        self.tensors = {k: torch.from_numpy(v).int().to(device) for k, v in arrays.items()}
        self.answers = torch.tensor(
            [r.get("answer", -1) for r in rows], dtype=torch.long, device=device
        )
        self.device = str(device)

    def batch(self, indices):
        ix = torch.as_tensor(indices, device=self.device, dtype=torch.long)
        return {k: v.index_select(0, ix) for k, v in self.tensors.items()}

    def to(self, device):
        self.tensors = {k: v.to(device) for k, v in self.tensors.items()}
        self.answers = self.answers.to(device)
        self.device = str(device)
        return self
