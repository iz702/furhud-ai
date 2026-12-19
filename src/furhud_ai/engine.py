"""CPU training and inference for two distinct protocols."""

import hashlib
import zipfile
from pathlib import Path

import numpy as np
import torch

from .config import RATES
from .config import SEEDS as SEEDS
from .ii.models import build_model as build_ii
from .records import ENCODERS, fingerprint, validate
from .structure.models import build_model as build_structure


def initialize(branch, kind, seed):
    if branch not in RATES or kind not in RATES[branch]:
        raise ValueError("model is not in this protocol")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("use an unsigned 32-bit seed")
    torch.manual_seed(seed)
    spec = dict(
        width=64, layers=2, heads=4, char_vocab=512, slots=4, mark_ids=ENCODERS[branch].MARK_IDS
    )
    if branch == "structure":
        model = build_structure(kind, **spec)
    else:
        model = build_ii(kind, **spec, cycles=16 if kind in ("AS", "GS") else 0)
        torch.manual_seed(seed + 1000003)
    model.protocol = branch
    model.variant = kind
    return model


def resolve_rate(branch, kind, learning_rate=None):
    """Keep the original schedule unless the caller specifies a positive finite rate."""
    if branch not in RATES or kind not in RATES[branch]:
        raise ValueError("model is not in this protocol")
    if learning_rate is None:
        return RATES[branch][kind]
    if (
        type(learning_rate) not in (int, float)
        or not 2**-149 <= learning_rate <= torch.finfo(torch.float32).max
    ):
        raise ValueError("learning rate must be in the positive finite float32 range")
    return float(learning_rate)


def train(branch, kind, seed, rows, epochs=4, batch_size=128, *, learning_rate=None):
    """Return the last epoch and the per-epoch mean training loss."""
    if epochs < 1 or batch_size < 1:
        raise ValueError("epochs and batch size must be positive")
    rate = resolve_rate(branch, kind, learning_rate)
    validate(branch, rows, train=True, batch_size=batch_size)
    model = initialize(branch, kind, seed)
    data = ENCODERS[branch].Corpus([dict(x, answer=x["choices"].index(x["gold"])) for x in rows])
    opt = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=0.01, foreach=False)
    history = []
    for epoch in range(1, epochs + 1):
        stream = [seed, epoch] + ([8801] if branch == "ii" else [])
        order = np.random.default_rng(np.random.SeedSequence(stream)).permutation(len(rows))
        model.train()
        total = 0.0
        for start in range(0, len(order), batch_size):
            ix = torch.as_tensor(order[start : start + batch_size])
            opt.zero_grad(set_to_none=True)
            logits = model(data.batch(ix))
            loss = torch.nn.functional.cross_entropy(logits, data.answers.index_select(0, ix))
            if not torch.isfinite(loss):
                raise ValueError("nonfinite training loss")
            loss.backward()
            opt.step()
            total += loss.item() * len(ix)
        history.append(total / len(rows))
    if not all(torch.isfinite(t).all() for t in model.parameters()):
        raise ValueError("nonfinite model after training")
    return model.eval(), history


def state_sha256(model):
    """Digest the named tensors, including buffers, in deterministic order."""
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        a = value.detach().cpu().contiguous().numpy()
        header = f"{name}|{a.dtype.str}|{a.shape}|{a.nbytes}\n"
        digest.update(header.encode("utf-8"))
        digest.update(a.tobytes())
    return digest.hexdigest()


@torch.inference_mode()
def predict(branch, model, rows, batch_size=128):
    if model.protocol != branch:
        raise ValueError("model and input protocols differ")
    validate(branch, rows, batch_size=batch_size)
    if batch_size < 1:
        raise ValueError("batch size must be positive")
    model.eval()
    digest = state_sha256(model)
    out = []
    for start in range(0, len(rows), batch_size):
        block = rows[start : start + batch_size]
        data = ENCODERS[branch].Corpus(block)
        scores = model(data.batch(range(len(block))))
        if not torch.isfinite(scores).all():
            raise ValueError("nonfinite prediction")
        for q, z in zip(block, scores.tolist(), strict=True):
            opts = q["choices"]
            out.append(
                dict(
                    id=q["id"],
                    variant=model.variant,
                    state_sha256=digest,
                    input_sha256=fingerprint(branch, q, model.variant, digest),
                    choices=opts,
                    scores=z,
                    prediction=opts[z.index(max(z))],
                )
            )
    return out


def save(path, branch, kind, model):
    if (model.protocol, model.variant) != (branch, kind):
        raise ValueError("incorrect model identifier")
    state = {name: t.detach().cpu().numpy() for name, t in model.state_dict().items()}
    with Path(path).open("xb") as file:
        np.savez(file, protocol=branch, variant=kind, **state)


def load(path, branch, kind):
    """Read only the numeric array format produced here. Never deserialize Python objects."""
    model = initialize(branch, kind, 0)
    template = model.state_dict()
    names = set(template) | {"protocol", "variant"}
    with zipfile.ZipFile(path) as archive:
        members = archive.infolist()
        if (
            len(members) != len(names)
            or {i.filename for i in members} != {n + ".npy" for n in names}
            or sum(i.file_size for i in members) > 2_000_000
        ):
            raise ValueError("unexpected archive")
    with np.load(path, allow_pickle=False) as arrays:
        if arrays["protocol"].item() != branch or arrays["variant"].item() != kind:
            raise ValueError("wrong protocol or model")
        state = {}
        for name, t in template.items():
            value = arrays[name]
            if (
                value.shape != t.numpy().shape
                or value.dtype != t.numpy().dtype
                or not np.isfinite(value).all()
            ):
                raise ValueError(f"invalid tensor {name}")
            if name == "encoder.mark_table" and not np.array_equal(value, t.numpy()):
                raise ValueError("unexpected mark table")
            if name == "encoder.characters.weight" and np.any(value[0]):
                raise ValueError("nonzero padding")
            state[name] = torch.from_numpy(value)
        model.load_state_dict(state, strict=True)
    return model.eval()
