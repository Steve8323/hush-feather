"""USR visual CTC and decoder scores for FLARE hypotheses."""

from functools import lru_cache
import math

import torch
import torch.nn.functional as F

CODE = "dd89f90b57dde7f951e1b4452a897095bb8ad17a4cd68e6c59a653043e8852c6"
CHECKPOINT = "42aef587d507aa390873b2744ffb3a306b37267fa88c803e6cb950112794d318"
SOURCE = "75d31912223bcd6d343e6e2464c348a1e353b6026659e727b5dea12b928fd4fd"
VIEWS = ("stock", "encoder", "mirror")


def tokenizer(vocab):
    # No unigram probabilities are supplied. Choose a deterministic exact segmentation.
    pieces = {vocab[i]: i for i in range(2, len(vocab) - 1) if "<" not in vocab[i]}
    width = max(map(len, pieces))

    @lru_cache(maxsize=32768)
    def segment(word):
        word = "▁" + word
        best = [None] * (len(word) + 1)
        best[0] = (0, ())
        for start in range(len(word)):
            if best[start] is None:
                continue
            count, ids = best[start]
            for end in range(start + 1, min(len(word), start + width) + 1):
                symbol = pieces.get(word[start:end])
                if symbol is None:
                    continue
                candidate = (count + 1, (*ids, symbol))
                if best[end] is None or candidate < best[end]:
                    best[end] = candidate
        return best[-1][1] if best[-1] is not None else None

    def tokenize(text):
        words = text.replace("’", "'").upper().split()
        chunks = [segment(word) for word in words]
        if not chunks or None in chunks:
            return None
        ids = tuple(token for chunk in chunks for token in chunk)
        if "".join(vocab[i] for i in ids).replace("▁", " ").strip() != " ".join(words):
            raise ValueError("USR segmentation did not round-trip")
        return ids

    return tokenize


def force(model, z, lp, candidates):
    # Right padding comes strictly after real targets, invisible through the causal mask.
    n = len(candidates)
    lengths = [len(ids) for ids in candidates]
    seq = [[model.sos, *ids, model.eos] + [0] * (max(lengths) - len(ids)) for ids in candidates]
    y = torch.tensor(seq, dtype=torch.long, device=z.device)
    size = y.shape[1] - 1
    mask = torch.ones(1, size, size, dtype=torch.bool, device=z.device).tril()
    states, _ = model.decoder(y[:, :-1], mask, z.unsqueeze(0).expand(n, -1, -1), None)
    logits = model.decoder.out_layer_v(states).float()
    losses = F.cross_entropy(logits.transpose(1, 2), y[:, 1:], ignore_index=0, reduction="none")
    decoder = -losses.sum(1)
    # No EOS in CTC. Keep full log-softmax probabilities, including blank at index zero.
    ctc = -F.ctc_loss(
        lp[:, None, :].expand(-1, n, -1).contiguous(),
        y[:, 1:-1].contiguous(),
        [len(z)] * n,
        lengths,
        blank=0,
        reduction="none",
    )
    pairs = torch.stack((ctc, decoder), 1).tolist()
    scores = {}
    for ids, (a, b) in zip(candidates, pairs, strict=True):
        if not (math.isfinite(a) and math.isfinite(b)):
            raise ArithmeticError("Nonfinite USR score")
        scores[ids] = dict(ctc=a, decoder=b, tokens=len(ids), n=len(ids) + 1)
    return scores
