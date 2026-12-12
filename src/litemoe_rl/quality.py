"""Document-level holdout and token-weighted, per-layer MoE evaluation."""

import hashlib
import math
import random
from collections.abc import Iterable

import torch


def split_documents(rows: Iterable[dict], validation_pct: int = 10) -> tuple[list[str], list[str]]:
    """Deduplicate normalized questions before splitting. Keep the first solution."""
    if not 0 < validation_pct < 100:
        raise ValueError("Need a non-empty split fraction")
    seen = set()
    train, dev = [], []
    for row in rows:
        question = " ".join(row["question"].split())
        key = question.casefold()
        if not key or key in seen:
            continue
        seen.add(key)
        digest = hashlib.sha256(key.encode()).digest()
        subset = dev if int.from_bytes(digest[:8], "big") % 100 < validation_pct else train
        subset.append(question + "\n" + row["answer"].strip())
    random.Random(123).shuffle(train)
    random.Random(321).shuffle(dev)
    return train, dev


def encode_documents(train: list[str], dev: list[str], vocab: int) -> tuple[torch.Tensor, torch.Tensor, str]:
    """Fit a reversible byte-level BPE on training documents only."""
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    trainer = trainers.BpeTrainer(
        vocab_size=vocab,
        special_tokens=["<eod>"],
        show_progress=False,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train_from_iterator(train, trainer=trainer)
    if tok.get_vocab_size() != vocab:
        raise ValueError("Corpus is too small to fit the requested BPE vocabulary")

    def encode(docs):
        ids = [i for item in tok.encode_batch(docs) for i in item.ids + [tok.token_to_id("<eod>")]]
        return torch.tensor(ids, dtype=torch.long)

    return encode(train), encode(dev), hashlib.sha256(tok.to_str().encode()).hexdigest()


def route_counts(routes: dict[int, torch.Tensor], experts: int, mask: torch.Tensor | None = None):
    """Pool raw assignments before normalization, including uneven batches or ranks."""
    result = []
    for layer in sorted(routes):
        idx = routes[layer]
        if mask is not None:
            if mask.shape != idx.shape[:-1]:
                raise ValueError("Active tokens must match route positions")
            idx = idx[mask.bool()]
        result.append(torch.bincount(idx.flatten().long(), minlength=experts))
    return torch.stack(result)


def layer_metrics(counts: torch.Tensor) -> list[dict]:
    if counts.ndim != 2 or (counts < 0).any() or (counts.sum(-1) == 0).any() or counts.size(1) < 2:
        raise ValueError("Expected positive assignment mass per layer and at least two experts")
    probs = counts.double() / counts.sum(-1, keepdim=True)
    return [
        {
            "maxvio": round(float(p.max() * p.numel() - 1), 6),
            "entropy_normalized": round(float(-torch.special.xlogy(p, p).sum()) / math.log(p.numel()), 6),
            "experts_used": int((p > 0).sum()),
            "assignments": int(c.sum()),
        }
        for p, c in zip(probs, counts, strict=True)
    ]
