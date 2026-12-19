"""FURHUD AI readers. All inputs are batched; equality IDs are local to each example."""

from __future__ import annotations

import math
from typing import Mapping, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .normalization import canonical


def masked_softmax(scores: Tensor, mask: Tensor, dim: int = -1) -> Tensor:
    weights = torch.softmax(scores.masked_fill(~mask, -1e4), dim=dim) * mask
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
        self.blocks = nn.ModuleList(TokenBlock(width, heads, width * 2) for _ in range(layers))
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
        # An order-sensitive lexical channel, an adjacent-character product channel,
        # the final character, and the sum of combining marks. Mean channels exclude padding.
        positional = (embeddings * self.char_position(pos)).sum(-2) / count
        adjacent = (embeddings[..., :-1, :] * embeddings[..., 1:, :]).sum(-2) / count
        last_index = (count - 1).unsqueeze(-1).expand(*count.shape, embeddings.size(-1))
        last = embeddings.gather(-2, last_index).squeeze(-2)
        marked = (embeddings * self.mark_table[chars].unsqueeze(-1)).sum(-2)
        features = self.word_form(torch.cat((positional, adjacent, last, marked), dim=-1))
        return features * valid.any(-1, keepdim=True), self.mark_form(marked)

    def forward(self, batch):
        context, question = batch["context"], batch["question"]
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
        sentence_pos = self.sentence_position(torch.arange(s, device=context.device).clamp_max(63))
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
        summary = gather_summary(seq[:, s * w : -3], qmask, self.encoder.query_scorer)
        source_scores = (self.query_read(summary)[:, None] * seq[:, : s * w]).sum(-1) / math.sqrt(d)
        source = masked_softmax(source_scores, cmask.flatten(1, 2))
        matches = equality[:, : s * w, -3:].to(source.dtype)
        evidence = (source[:, :, None] * matches).sum(1)
        logits = (
            self.option_read(seq[:, -3:]).squeeze(-1)
            + F.softplus(self.score_scale) * (evidence + 1e-6).log()
        )
        return (logits, {"source": source.reshape(b, s, w)}) if return_state else logits


class EventMemory(nn.Module):
    """Shared question-only reader and two-step event memory for G/A/U/I/H."""

    def __init__(self, kind, encoder, width, slots):
        super().__init__()
        self.kind, self.encoder, self.width, self.slots = kind, encoder, width, slots
        self.rank = min(3, slots)
        self.cycles = 0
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
        # The generic slots use ordinary independent learned queries. A instead
        # compares competing local analyses per word, then contextual evidence reranks them.
        width_scale = math.sqrt(self.width)
        form = raw if self.kind == "G" else morphology
        prior = F.linear(form, self.form_analyses) / width_scale
        evidence = F.linear(self.write_key(enc), self.evidence_analyses) / width_scale
        if self.kind == "G":
            analysis = prior + evidence
        else:
            analysis = (prior.log_softmax(-1) + evidence).log_softmax(-1)
        written = masked_softmax(analysis.transpose(-2, -1), mask.unsqueeze(-2))
        # A binds its transport directly to one learned predicate distribution. G
        # conditions an equal-rank mixer on the aggregate of its generic write slots.
        # The independent summary query still indexes G's sentences for the reader.
        selector = masked_softmax(self.predicate_score(enc).squeeze(-1), mask)
        event = (selector.unsqueeze(-1) * enc).sum(-2)
        b, s = event.shape[:2]
        transport_input = (written @ enc).mean(-2) if self.kind == "G" else event
        dynamic = self.transport(transport_input).reshape(b, s, 2, self.slots, self.rank)
        values = self.transport_base if self.kind == "U" else self.transport_base + dynamic
        left, right = values.unbind(-3)
        L = left @ right.transpose(-2, -1) / math.sqrt(self.rank)
        mixing = canonical(L, self.cycles)
        if self.kind == "U":
            mixing = mixing.expand(b, s, -1, -1)
        address = mixing @ written
        return address, event, dynamic, mixing, written, selector, L

    @staticmethod
    def intervene(address, mask, patches):
        if isinstance(patches, Mapping):
            patches = [patches]
        b, s, k, w = address.shape
        device = address.device
        row = torch.arange(b, device=device)
        sentence_ids = torch.arange(s, device=device)[None, :, None, None]
        slot_ids = torch.arange(k, device=device)[None, None, :, None]
        for change in patches:
            si = torch.as_tensor(change["sentence"], device=device).expand(b)
            ki = torch.as_tensor(change["slot"], device=device).expand(b)
            if (
                si.dtype not in (torch.int32, torch.int64)
                or ki.dtype not in (torch.int32, torch.int64)
                or ((si < 0) | (si >= s) | (ki < 0) | (ki >= k)).any()
                or not mask[row, si].any(-1).all()
            ):
                raise ValueError("invalid intervention target")
            donor = torch.as_tensor(change["address"], dtype=address.dtype, device=device).expand(
                b, w
            )
            donor = donor.clamp_min(0) * mask[row, si]
            if not torch.isfinite(donor).all() or (donor.sum(-1) <= 0).any():
                raise ValueError("invalid intervention address")
            donor = donor / donor.sum(-1, keepdim=True).clamp_min(1e-12)
            target = sentence_ids.eq(si[:, None, None, None]) & slot_ids.eq(ki[:, None, None, None])
            address = torch.where(target, donor[:, None, None], address)
        return address

    def forward(self, batch: Mapping[str, Tensor], return_state=False, patch=None):
        enc, raw, morphology, mask, qt, qmask, question = self.encoder(batch)
        b, s, w, d = enc.shape
        k = self.slots
        address, event, dynamic, mixing, analyses, predicate, L = self.write(
            enc, raw, morphology, mask
        )
        if patch is not None and not callable(patch):
            address = self.intervene(address, mask, patch)
        slot = address @ enc + self.evidence_analyses
        event_ok = mask.any(-1)
        queries = self.query_stage(question).reshape(b, 5, d) / math.sqrt(d)
        q_start, q_seed, q_dest, q_entry, q_exit = queries.unbind(1)
        seed = (slot * q_seed[:, None, None, :]).sum(-1)
        entry = (slot * q_entry[:, None, None, :]).sum(-1)
        out = (slot * q_exit[:, None, None, :]).sum(-1)
        if self.kind == "U":
            # Keep the projection active under unconditional transport. Its full
            # factors provide query-dependent slot read biases, never a transport matrix.
            read_features = question[:, : self.rank]
            seed = seed + (dynamic[:, :, 0] * read_features[:, None, None]).sum(-1)
            entry = entry + (dynamic[:, :, 1] * read_features[:, None, None]).sum(-1)
        flat_ids = batch["context_id"].reshape(b, s * w)
        option_match = identity_matrix(flat_ids, batch["choices_id"]).to(enc.dtype)
        if self.kind == "I":
            # The writer and final decoder are identical to A. The intermediate
            # reference step reuses the grammatical contextual vectors. Unit-length
            # vectors yield affinity exp(8*(cos-1)) in (0,1], with a value of one
            # for identical directions. The normal reader normalizes over destinations.
            contextual = F.normalize(enc.flatten(1, 2), dim=-1)
            cosine = (contextual @ contextual.transpose(-2, -1)).clamp(-1, 1)
            valid = mask.flatten(1, 2)
            spelling = (8 * (cosine - 1)).exp() * (valid[:, :, None] & valid[:, None, :])
        else:
            spelling = identity_matrix(flat_ids, flat_ids).to(enc.dtype)
        question_match = identity_matrix(flat_ids, batch["question_id"]).to(enc.dtype)
        named = masked_softmax(self.question_mention(qt).squeeze(-1), qmask)
        anchored = (question_match @ named.unsqueeze(-1)).reshape(b, s, w)
        # Query-conditioned entry slots determine how much the named anchor supports an event.
        anchor = ((address @ anchored.unsqueeze(-1)).squeeze(-1) * entry.softmax(-1)).sum(-1)
        start_logits = (event * q_start[:, None]).sum(-1) + F.softplus(self.gains[0]) * torch.log1p(
            20 * anchor
        )
        start = masked_softmax(start_logits, event_ok)
        intermediate = (seed.softmax(-1).unsqueeze(-1) * address).sum(-2)
        if callable(patch):
            intermediate = patch(intermediate)
        # Retain source sentence while distributing each intermediate mention's mass
        # to matching positions in every candidate destination sentence.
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
            + (overlap + 1e-8).log()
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
        logits = F.softplus(self.gains[1]) * (evidence + 1e-7).log()
        if return_state:
            return logits, dict(
                address=address,
                source=source,
                L=L,
                transport=mixing,
                analyses=analyses,
                predicate=predicate,
                transition=transition,
                start=start,
                intermediate=intermediate,
                final_roles=final_roles,
            )
        return logits


class GeneralMemoryModel(EventMemory):
    def __init__(self, encoder, width, slots):
        super().__init__("G", encoder, width, slots)


class AbjadModel(EventMemory):
    def __init__(self, kind, encoder, width, slots):
        super().__init__(kind, encoder, width, slots)


def build_model(
    kind,
    width=64,
    layers=2,
    heads=4,
    char_vocab=512,
    slots=4,
    mark_ids: Sequence[int] | None = None,
    cycles=0,
):
    """AR/AS use predicate-conditioned writes, G/GS general memory, T a sequence."""
    label = kind.upper()
    if label not in ("AS", "AR", "G", "GS", "T"):
        raise ValueError("unsupported II model")
    kind = {"AS": "A", "AR": "A", "GS": "G"}.get(label, label)
    if type(cycles) is not int or cycles < 0 or (cycles > 0) != (label in ("AS", "GS")):
        raise ValueError("AS and GS require positive cycles, others require zero")
    if kind not in ("T", "G", "A", "U", "I", "H") or width % heads or slots < 2 or layers < 1:
        raise ValueError(f"Unsupported architecture {kind=} {width=} {heads=} {slots=} {layers=}")
    if mark_ids is None:
        # Default char IDs follow (Arabic-block codepoint - 0x0600 + 1).
        import unicodedata

        mark_ids = [
            i + 1
            for i in range(256)
            if unicodedata.combining(chr(0x600 + i)) and i + 1 < char_vocab
        ]
    encoder = CommonEncoder(width, layers, heads, char_vocab, mark_ids)
    if kind == "T":
        return SequentialModel(encoder, width, heads, slots)
    m = (
        GeneralMemoryModel(encoder, width, slots)
        if kind == "G"
        else AbjadModel(kind, encoder, width, slots)
    )
    m.cycles = cycles
    return m
