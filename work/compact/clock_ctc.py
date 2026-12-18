"""From the Hush visual research reader, wsp/avola/decode.py. See turn_helpers.py."""

import numpy as np


def align(logp, ids):
    """Viterbi over the CTC blank-interleaved target. Return token frame bounds."""
    if not ids:
        return []
    if min(ids) <= 0 or max(ids) >= logp.shape[1] or len(logp) < len(ids):
        raise ValueError("Invalid token or length")
    target = np.zeros(2 * len(ids) + 1, dtype=int)
    target[1::2] = ids
    score = np.full(len(target), -np.inf)
    score[0] = 0.0
    pred = np.empty((len(logp), len(target)), np.uint8)
    jump = (target[2:] != target[:-2]) & (target[2:] != 0)
    for t, row in enumerate(logp[:, target]):
        # Stay on this token, move one state or skip a blank between unlike labels.
        choices = np.full((3, len(target)), -np.inf)
        choices[0] = score
        choices[1, 1:] = score[:-1]
        choices[2, 2:] = np.where(jump, score[:-2], -np.inf)
        pred[t] = choices.argmax(axis=0)
        score = choices.max(axis=0) + row
    state = len(target) - 2 + int(score[-2:].argmax())
    if not np.isfinite(score[state]):
        raise ValueError("No legal CTC alignment")
    path = np.empty(len(logp), dtype=int)
    for t in range(len(logp) - 1, -1, -1):
        path[t] = state
        state -= int(pred[t, state])
    if state:
        raise AssertionError("Bad backtrack")
    return [
        (int(path.searchsorted(s)), int(path.searchsorted(s + 1))) for s in range(1, len(target), 2)
    ]


def words(tokens, ids, bounds, origin, frame_step):
    """Merge SentencePiece fragments and place each word at its aligned center."""
    groups = []
    for tid, (a, b) in zip(ids, bounds, strict=True):
        piece = tokens[tid]
        if piece.startswith("▁") or not groups:
            groups.append(["", a, b])
        groups[-1][0] += piece.lstrip("▁")
        groups[-1][2] = b
    return [
        dict(word=w, mid=round(origin + (a + b) * frame_step / 2, 6)) for w, a, b in groups if w
    ]
