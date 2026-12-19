"""Historical T and H replays for the CPU regression suite. No imports from the installed reader.

Only for the fixed, public teaching rows. The two archived T paths
are the same except for the choice count. The encoder, attention blocks,
token routines and scoring expressions are frozen copies. Keep this file
independent when changing the production reader.
"""

from __future__ import annotations

import json
import math
import re
import unicodedata as ud
from functools import lru_cache
from pathlib import Path
from typing import Mapping

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

MARK_IDS = [c - 0x600 + 1 for c in range(0x600, 0x700) if ud.category(chr(c)).startswith("M")]


@lru_cache(maxsize=16384)
def code(word):
    ids = []
    for c in word:
        point = ord(c)
        if 1536 <= point < 1792:
            ids.append(point - 1536 + 1)
        elif point < 128:
            ids.append(257 + point)
        else:
            ids.append(385)
            ids.extend((1 + b for b in c.encode("utf-8")))
    return tuple(ids)


@lru_cache(maxsize=16384)
def base(word):
    return "".join((c for c in word if not ud.category(c).startswith("M")))


def words(text):
    return tuple(re.findall("[^\\s.؟?!،,؛;]+", text))


@lru_cache(maxsize=20000)
def tokenize_context(context):
    return tuple((w for s in re.split("[.!؟?\\n]+", context) if (w := words(s))))


def fields(row, count):
    c = tokenize_context(row["context"])
    q = words(row["question"])
    choices = tuple((" ".join(words(x)) for x in row["choices"]))
    if len(choices) != count or not all(choices) or (not c) or (not q):
        raise ValueError("Expected choices and nonempty question/context required")
    return (c, q, choices)


class Corpus:
    def __init__(self, rows, count, device="cpu"):
        self.rows = rows
        self.ids = [r["id"] for r in rows]
        if len(set(self.ids)) != len(rows):
            raise ValueError("Duplicate question ID")
        values = [fields(r, count) for r in rows]
        n = len(rows)
        s, w, q, l = (5, 5, 4, 16) if count == 2 else (7, 5, 3, 16)
        for cs, qs, opts in values:
            s = max(s, len(cs))
            q = max(q, len(qs))
            w = max(w, max(map(len, cs)))
            l = max(l, max((len(code(t)) for sent in (*cs, qs, opts) for t in sent)))
        self.shape = (s, w, q, l)
        if s > 64 or max(w, q) > 128 or l > 96:
            raise ValueError("positional capacity exceeded")
        if any((len({base(x) for x in opts}) != count for _, _, opts in values)):
            raise ValueError("duplicate choice")
        arrays = {}
        for k, shape in [("context", (n, s, w)), ("question", (n, q)), ("choices", (n, count))]:
            arrays[k] = np.zeros((*shape, l), dtype=np.int16)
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
                    loc = (
                        (i, j, slice(0, len(seg))) if k == "context" else (i, slice(0, len(seg)))
                    )
                    arrays[k][loc] = [encoded(t) for t in seg]
                    arrays[k + "_id"][loc] = [local[base(t)] for t in seg]
        self.tensors = {k: torch.from_numpy(v).int().to(device) for k, v in arrays.items()}
        self.answers = torch.tensor(
            [r.get("answer", -1) for r in rows], dtype=torch.long, device=device
        )
        self.device = str(device)

    def batch(self, indices):
        ix = torch.as_tensor(indices, device=self.device, dtype=torch.long)
        return {k: v.index_select(0, ix) for k, v in self.tensors.items()}


def masked_softmax(scores: Tensor, mask: Tensor, dim: int = -1) -> Tensor:
    weights = torch.softmax(scores.masked_fill(~mask, -10000.0), dim=dim) * mask
    return weights / weights.sum(dim=dim, keepdim=True).clamp_min(1e-12)


def gather_summary(tokens: Tensor, mask: Tensor, scorer: nn.Linear) -> Tensor:
    weights = masked_softmax(scorer(tokens).squeeze(-1), mask)
    return (weights.unsqueeze(-1) * tokens).sum(-2)


class TokenBlock(nn.Module):
    """Pre-norm transformer. The optional per-head bias denotes identical mention spellings."""

    def __init__(self, width: int, heads: int, ff_width: int, identity: bool = False):
        super().__init__()
        self.heads = heads
        self.width = width
        self.qkv = nn.Linear(width, width * 3)
        self.out = nn.Linear(width, width)
        self.ff = nn.Sequential(nn.Linear(width, ff_width), nn.GELU(), nn.Linear(ff_width, width))
        self.norm_attn = nn.LayerNorm(width)
        self.norm_ff = nn.LayerNorm(width)
        if identity:
            self.equality_bias = nn.Parameter(torch.full((heads,), 1.0))

    def forward(self, tokens: Tensor, mask: Tensor, equality: Tensor | None = None) -> Tensor:
        batch, size, width = tokens.shape
        split = self.qkv(self.norm_attn(tokens)).reshape(
            batch, size, 3, self.heads, width // self.heads
        )
        q, k, v = split.permute(2, 0, 3, 1, 4).unbind(0)
        logits = q @ k.transpose(-2, -1) / math.sqrt(width // self.heads)
        if equality is not None:
            logits = logits + self.equality_bias[None, :, None, None] * equality[:, None]
        attention = masked_softmax(logits, mask[:, None, None, :])
        values = (attention @ v).transpose(1, 2).reshape(batch, size, width)
        tokens = tokens + self.out(values)
        return (tokens + self.ff(self.norm_ff(tokens))) * mask.unsqueeze(-1)


class CommonEncoder(nn.Module):
    def __init__(self, width, layers, heads, char_vocab, mark_ids):
        super().__init__()
        char_width = min(24, max(8, width // 3))
        self.characters = nn.Embedding(char_vocab, char_width, padding_idx=0)
        self.char_position = nn.Embedding(96, char_width)
        self.word_form = nn.Linear(4 * char_width, width)
        self.mark_form = nn.Linear(char_width, width, bias=False)
        self.word_position = nn.Embedding(128, width)
        self.sentence_position = nn.Embedding(64, width)
        self.question_tag = nn.Parameter(torch.empty(width))
        self.blocks = nn.ModuleList((TokenBlock(width, heads, width * 2) for _ in range(layers)))
        self.norm = nn.LayerNorm(width)
        self.query_scorer = nn.Linear(width, 1)
        marks = torch.zeros(char_vocab, dtype=torch.bool)
        if mark_ids:
            marks[list(mark_ids)] = True
        self.register_buffer("mark_table", marks)
        nn.init.normal_(self.question_tag, std=0.1)
        nn.init.normal_(self.word_position.weight, std=0.12)
        nn.init.normal_(self.sentence_position.weight, std=0.12)

    def word(self, chars: Tensor) -> tuple[Tensor, Tensor]:
        valid = chars.ne(0)
        count = valid.sum(-1, keepdim=True).clamp_min(1)
        embeddings = self.characters(chars)
        pos = torch.arange(chars.size(-1), device=chars.device).clamp_max(95)
        positional = (embeddings * self.char_position(pos)).sum(-2) / count
        adjacent = (embeddings[..., :-1, :] * embeddings[..., 1:, :]).sum(-2) / count
        last_index = (count - 1).unsqueeze(-1).expand(*count.shape, embeddings.size(-1))
        last = embeddings.gather(-2, last_index).squeeze(-2)
        marked = (embeddings * self.mark_table[chars].unsqueeze(-1)).sum(-2)
        features = self.word_form(torch.cat((positional, adjacent, last, marked), dim=-1))
        return (features * valid.any(-1, keepdim=True), self.mark_form(marked))

    def forward(self, batch):
        context, question = (batch["context"], batch["question"])
        b, s, w, l = context.shape
        q = question.shape[1]
        extent = max(w, q)
        char_extent = max(l, question.shape[-1])
        all_chars = torch.cat(
            (
                F.pad(context, (0, char_extent - l, 0, extent - w)),
                F.pad(question[:, None], (0, char_extent - question.shape[-1], 0, extent - q)),
            ),
            dim=1,
        )
        valid = all_chars.ne(0).any(-1)
        raw, morphology = self.word(all_chars)
        sentence_pos = self.sentence_position(
            torch.arange(s, device=context.device).clamp_max(63)
        )
        sentence_pos = torch.cat((sentence_pos, self.question_tag[None]), 0)
        word_pos = self.word_position(torch.arange(extent, device=context.device).clamp_max(127))
        tokens = raw + morphology + sentence_pos[None, :, None, :] + word_pos[None, None, :, :]
        tokens = tokens.flatten(0, 1)
        token_mask = valid.flatten(0, 1)
        for block in self.blocks:
            tokens = block(tokens, token_mask)
        tokens = (self.norm(tokens) * token_mask.unsqueeze(-1)).reshape(b, s + 1, extent, -1)
        question_tokens = tokens[:, s, :q]
        summary = gather_summary(question_tokens, valid[:, s, :q], self.query_scorer)
        return (
            tokens[:, :s, :w],
            raw[:, :s, :w],
            morphology[:, :s, :w],
            valid[:, :s, :w],
            question_tokens,
            valid[:, s, :q],
            summary,
        )


def identity_matrix(left: Tensor, right: Tensor) -> Tensor:
    return (
        (left[..., :, None] == right[..., None, :])
        & left[..., :, None].ne(0)
        & right[..., None, :].ne(0)
    )


class SequentialModel(nn.Module):
    """A shared strong option head reads the story and question together across two joint attention passes."""

    def __init__(self, encoder, width, heads, slots):
        super().__init__()
        self.encoder = encoder
        self.choice_tag = nn.Parameter(torch.empty(width))
        nn.init.normal_(self.choice_tag, std=0.1)
        self.direct_block = TokenBlock(width, heads, width, identity=True)
        self.query_read = nn.Linear(width, width)
        self.option_read = nn.Linear(width, 1)
        self.score_scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, batch: Mapping[str, Tensor], return_state=False, patch=None):
        if patch is not None:
            raise ValueError("T has no event-slot address to replace")
        enc, _, _, cmask, qt, qmask, _ = self.encoder(batch)
        b, s, w, d = enc.shape
        count = batch["choices"].shape[1]
        choice, choice_marks = self.encoder.word(batch["choices"])
        choice = choice + choice_marks + self.choice_tag
        ids = torch.cat(
            (batch["context_id"].reshape(b, -1), batch["question_id"], batch["choices_id"]), -1
        )
        equality = identity_matrix(ids, ids)
        seq = torch.cat((enc.flatten(1, 2), qt, choice), 1)
        valid = torch.cat((cmask.flatten(1, 2), qmask, batch["choices"].ne(0).any(-1)), 1)
        for _ in range(2):
            seq = self.direct_block(seq, valid, equality)
        summary = gather_summary(seq[:, s * w : -count], qmask, self.encoder.query_scorer)
        source_scores = (self.query_read(summary)[:, None] * seq[:, : s * w]).sum(-1) / math.sqrt(
            d
        )
        source = masked_softmax(source_scores, cmask.flatten(1, 2))
        matches = equality[:, : s * w, -count:].to(source.dtype)
        evidence = (source[:, :, None] * matches).sum(1)
        logits = (
            self.option_read(seq[:, -count:]).squeeze(-1)
            + F.softplus(self.score_scale) * (evidence + 1e-06).log()
        )
        return (logits, {"source": source.reshape(b, s, w)}) if return_state else logits


class HistoricalMemory(nn.Module):
    """Shared question-only reader and two-step event memory for G/A/U/I/H."""

    def __init__(self, kind, encoder, width, slots):
        super().__init__()
        self.kind, self.encoder, self.width, self.slots = (kind, encoder, width, slots)
        self.rank = min(3, slots)
        self.write_key = nn.Linear(width, width)
        self.form_analyses = nn.Parameter(torch.empty(slots, width))
        self.evidence_analyses = nn.Parameter(torch.empty(slots, width))
        self.predicate_score = nn.Linear(width, 1)
        self.transport = nn.Linear(width, 2 * slots * self.rank, bias=False)
        self.transport_base = nn.Parameter(torch.empty(2, slots, self.rank))
        self.query_stage = nn.Linear(width, 5 * width)
        self.question_mention = nn.Linear(width, 1)
        self.stay_score = nn.Linear(width, 1)
        self.role_step = nn.Parameter(torch.eye(slots))
        self.gains = nn.Parameter(torch.tensor([2.0, 1.0]))
        nn.init.normal_(self.form_analyses, std=0.25)
        nn.init.normal_(self.evidence_analyses, std=0.25)
        nn.init.normal_(self.transport_base, std=0.65)

    def write(self, enc, raw, morphology, mask):
        width_scale = math.sqrt(self.width)
        form = raw if self.kind == "G" else morphology
        prior = F.linear(form, self.form_analyses) / width_scale
        evidence = F.linear(self.write_key(enc), self.evidence_analyses) / width_scale
        if self.kind == "G":
            analysis = prior + evidence
        else:
            analysis = (prior.log_softmax(-1) + evidence).log_softmax(-1)
        written = masked_softmax(analysis.transpose(-2, -1), mask.unsqueeze(-2))
        selector = masked_softmax(self.predicate_score(enc).squeeze(-1), mask)
        event = (selector.unsqueeze(-1) * enc).sum(-2)
        b, s = event.shape[:2]
        transport_input = (written @ enc).mean(-2) if self.kind == "G" else event
        dynamic = self.transport(transport_input).reshape(b, s, 2, self.slots, self.rank)
        values = self.transport_base if self.kind == "U" else self.transport_base + dynamic
        left, right = values.unbind(-3)
        mixing = (left @ right.transpose(-2, -1) / math.sqrt(self.rank)).softmax(-1)
        if self.kind == "U":
            mixing = mixing.expand(b, s, -1, -1)
        address = mixing @ written
        return (address, event, dynamic, mixing, written, selector)

    def forward(self, batch: Mapping[str, Tensor], return_state=False, patch=None):
        enc, raw, morphology, mask, qt, qmask, question = self.encoder(batch)
        b, s, w, d = enc.shape
        k = self.slots
        address, event, dynamic, mixing, analyses, predicate = self.write(
            enc, raw, morphology, mask
        )
        if patch is not None:
            raise ValueError("no interventions in this replay")
        slot = address @ enc + self.evidence_analyses
        event_ok = mask.any(-1)
        queries = self.query_stage(question).reshape(b, 5, d) / math.sqrt(d)
        q_start, q_seed, q_dest, q_entry, q_exit = queries.unbind(1)
        seed = (slot * q_seed[:, None, None, :]).sum(-1)
        entry = (slot * q_entry[:, None, None, :]).sum(-1)
        out = (slot * q_exit[:, None, None, :]).sum(-1)
        if self.kind == "U":
            read_features = question[:, : self.rank]
            seed = seed + (dynamic[:, :, 0] * read_features[:, None, None]).sum(-1)
            entry = entry + (dynamic[:, :, 1] * read_features[:, None, None]).sum(-1)
        flat_ids = batch["context_id"].reshape(b, s * w)
        option_match = identity_matrix(flat_ids, batch["choices_id"]).to(enc.dtype)
        if self.kind == "I":
            contextual = F.normalize(enc.flatten(1, 2), dim=-1)
            cosine = (contextual @ contextual.transpose(-2, -1)).clamp(-1, 1)
            valid = mask.flatten(1, 2)
            spelling = (8 * (cosine - 1)).exp() * (valid[:, :, None] & valid[:, None, :])
        else:
            spelling = identity_matrix(flat_ids, flat_ids).to(enc.dtype)
        question_match = identity_matrix(flat_ids, batch["question_id"]).to(enc.dtype)
        named = masked_softmax(self.question_mention(qt).squeeze(-1), qmask)
        anchored = (question_match @ named.unsqueeze(-1)).reshape(b, s, w)
        anchor = ((address @ anchored.unsqueeze(-1)).squeeze(-1) * entry.softmax(-1)).sum(-1)
        start_logits = (event * q_start[:, None]).sum(-1) + F.softplus(
            self.gains[0]
        ) * torch.log1p(20 * anchor)
        start = masked_softmax(start_logits, event_ok)
        intermediate = (seed.softmax(-1).unsqueeze(-1) * address).sum(-2)
        mentions = (intermediate.unsqueeze(-2) @ spelling.reshape(b, s, w, s * w)).reshape(
            b, s, s, w
        )
        overlap = (mentions[:, :, :, None, :] * address[:, None, :, :, :]).sum(-1)
        same = torch.eye(s, device=enc.device, dtype=torch.bool)[None, :, :, None]
        eligible = event_ok[:, None, :, None] & (overlap.gt(0) | same)
        if self.kind == "H":
            eligible = eligible & same
        edge_logits = (event * q_dest[:, None]).sum(-1)[:, None, :, None] + entry[:, None]
        edge_logits = (
            edge_logits
            + (overlap + 1e-08).log()
            + self.stay_score(question)[:, None, None, :] * same
        )
        transition = masked_softmax(
            edge_logits.flatten(-2), eligible.expand_as(edge_logits).flatten(-2)
        ).reshape(b, s, s, k)
        arrival = (start[:, :, None, None] * transition).sum(1)
        exit_roles = (out[:, :, None, :] + self.role_step).softmax(-1)
        final_roles = (arrival.unsqueeze(-2) @ exit_roles).squeeze(-2)
        source = (address * final_roles.unsqueeze(-1)).sum(-2)
        evidence = (source.reshape(b, 1, s * w) @ option_match).squeeze(1)
        logits = F.softplus(self.gains[1]) * (evidence + 1e-07).log()
        if return_state:
            return (
                logits,
                dict(
                    address=address,
                    source=source,
                    transport=mixing,
                    analyses=analyses,
                    predicate=predicate,
                    transition=transition,
                    start=start,
                    intermediate=intermediate,
                    final_roles=final_roles,
                ),
            )
        return logits


def replay(branch, kind="T"):
    """Compute initial and post-AdamW raw scores on this machine, independently of the release."""
    count, seed = {"structure": (2, 17), "ii": (3, 211)}[branch]
    root = Path(__file__).resolve().parents[1] / "examples"

    def read_rows(suffix):
        f = root / (branch + suffix + ".jsonl")
        return [json.loads(v) for v in f.read_text(encoding="utf-8").splitlines()]

    x = read_rows("")
    rows = x + [dict(q, id=q["id"] + "-rev", choices=q["choices"][::-1]) for q in x]
    test = Corpus(rows, count)
    train = Corpus(
        [dict(q, answer=q["choices"].index(q["gold"])) for q in read_rows("-train")], count
    )
    if len(train.ids) != 32 or len(test.ids) != 8:
        raise ValueError("unexpected historical tutorial inputs")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        encoder = CommonEncoder(64, 2, 4, 512, MARK_IDS)
        if kind == "T":
            m = SequentialModel(encoder, 64, 4, 4)
        elif kind == "H" and branch == "structure":
            m = HistoricalMemory("H", encoder, 64, 4)
        else:
            raise ValueError("unexpected historical reader")
        if branch == "ii":
            torch.manual_seed(seed + 1000003)
        opt = torch.optim.AdamW(
            m.parameters(), lr=0.0007 if kind == "T" else 0.002, weight_decay=0.01, foreach=False
        )
        rng = np.random.default_rng(
            np.random.SeedSequence([seed, 1] if count == 2 else [seed, 1, 8801])
        )
        ix = rng.permutation(np.arange(len(train.ids)) if count == 2 else len(train.ids))

        def scores():
            with torch.inference_mode():
                return m.eval()(test.batch(range(len(test.ids)))).tolist()

        before = scores()
        m.train()
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(
            m(train.batch(ix)), train.answers.index_select(0, torch.as_tensor(ix))
        )
        loss.backward()
        if kind == "H":
            opt.step()
            return dict(initial=before, after_step=scores())
        gradient = m.option_read.bias.grad.item()
        opt.step()
        return dict(
            initial=before, after_step=scores(), bias=m.option_read.bias.item(), gradient=gradient
        )
