"""Exact log-domain CTC prefix mass for a proposed token shortlist.

The scan is over time. We retain forward variables only for selected
extensions. Consecutive copies of the same token require a separating blank.
No search or decisions use alignment to a reference transcript.
"""

import torch

LOG_ZERO = -1.0e15


def initial(blank):
    """Blank log probabilities [batch,time]. Start at the empty prefix."""
    return torch.full_like(blank, LOG_ZERO), blank.cumsum(-1)


def shifted(x, start):
    return torch.nn.functional.pad(x[..., :-1], (1, 0), value=start)


def incoming(state, last, ids, first):
    """Previously emitted the parent by t-1, with the legal ending for each token."""
    nonblank, blank = state
    either = shifted(torch.logaddexp(nonblank, blank), 0.0 if first else LOG_ZERO)
    repeat = shifted(blank, LOG_ZERO)
    return torch.where((ids == last[:, None])[:, :, None], repeat[:, None], either[:, None])


def next_mass(state, last, ids, emit, first):
    """The candidate's first emission times partition all paths with this prefix."""
    return torch.logsumexp(incoming(state, last, ids, first) + emit, dim=-1)


def advance(state, last, ids, emit, blank, first):
    """Run-length recurrence via two parallel prefix scans in float64.

    Once the last token starts, every frame to its right is either more
    of that token or trailing blanks. A second run changes the label sequence.
    """
    entry = incoming(state, last, ids[:, None], first)[:, 0].double()
    cumulative = emit.double().cumsum(-1)
    active = cumulative + torch.logcumsumexp(entry - shifted(cumulative, 0.0), dim=-1)
    quiet = blank.double().cumsum(-1)
    silent = quiet + torch.logcumsumexp(shifted(active - quiet, LOG_ZERO), dim=-1)
    return active.float(), silent.float()


def finish(state):
    return torch.logaddexp(*state)[:, -1]
