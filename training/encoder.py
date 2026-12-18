"""Train the rank-80 visual update in Feather's last FLARE encoder block.

Use a separately obtained stock FLARE checkpoint and supervised visual feature
shards. See ENCODER.md. This command stops at the 500-step screen or earlier.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
from statistics import mean
import sys


SEEDS = (11, 23, 47)
ARMS = ('ff', 'twin', 'lora')
RANK = 80
BATCH = 8
SCREEN = 500
PARAMETER = 'encoder.layers.17.mlp2.down_proj.weight'


def check(ok, message):
    if not ok:
        raise ValueError(message)


def valid_id(value):
    return isinstance(value, str) and bool(value) and value == value.strip()


def validate(clips, split, seen, owners):
    """Require all participants, including partners, to stay within a single split."""
    check(split in ('train', 'dev') and isinstance(clips, list) and clips, 'Invalid split')
    for row in clips:
        check(isinstance(row, dict) and set(row) == {'id', 'session', 'people', 'frames', 'tokens'},
              'Wrong metadata fields')
        check(valid_id(row['id']) and row['id'] not in seen, 'Invalid or repeated clip ID')
        seen.add(row['id'])
        people = row['people']
        check(valid_id(row['session']) and isinstance(people, list) and people
              and all(map(valid_id, people)) and len(set(people)) == len(people), 'Bad session metadata')
        for key in [('session', row['session']), *(('person', p) for p in people)]:
            check(owners.setdefault(key, split) == split, 'Session or participant crosses splits')
        check(type(row['frames']) is int and 1 <= row['frames'] <= 2047, 'Invalid frame count')
        check(isinstance(row['tokens'], list) and row['tokens'] and
              all(type(t) is int and 4 <= t < 1000 for t in row['tokens']), 'Invalid target tokens')


def read(torch, root):
    from safetensors import safe_open
    seen, owners = set(), {}
    result = {}
    for split in ('train', 'dev'):
        rows = result[split] = []
        for path in sorted((root / split).glob('*.safetensors')):
            with safe_open(str(path), framework='pt', device=0) as f:
                check(set(f.keys()) == {'features'}, 'Expected a single features tensor')
                clips = json.loads((f.metadata() or {}).get('clips', 'null'))
                validate(clips, split, seen, owners)
                n = sum(row['frames'] for row in clips)
                x = f.get_tensor('features').detach()
                check(x.shape == (n, 768) and x.is_cuda and x.dtype == torch.float32
                      and torch.isfinite(x).all(), 'Expected finite FP32 CUDA features [frames, 768]')
            start = 0
            for clip in clips:
                stop = start + clip['frames']
                rows.append((x[start:stop], [2, *clip['tokens'], 2]))
                start = stop
        check(rows, f'No data for {split}')
    return result


def plan(lengths, seed, steps):
    """Shuffle in groups of 64 clips, then group similar frame counts within each."""
    check(lengths and 4 <= steps <= SCREEN and steps % 4 == 0, 'Invalid data size or schedule')
    rng = random.Random(seed)
    indices = list(range(len(lengths)))
    order = []
    while len(order) < steps:
        rng.shuffle(indices)
        batches = []
        for start in range(0, len(indices), 8 * BATCH):
            group = sorted(indices[start:start+8*BATCH], key=lengths.__getitem__)
            batches.extend(group[i:i+BATCH] for i in range(0, len(group), BATCH))
        rng.shuffle(batches)
        order.extend(batches)
    return order[:steps]


def adapter(torch, arm, seed, device):
    check(arm in ARMS, 'Unknown experiment')
    linear = torch.nn.functional.linear

    class Update(torch.nn.Module):
        def __init__(self):
            super().__init__()
            generator = torch.Generator(device=device).manual_seed(seed)
            a = torch.randn((RANK, 3072), generator=generator, device=device, dtype=torch.float32)
            self.A = torch.nn.Parameter(a / math.sqrt(3072))
            self.B = torch.nn.Parameter(a.new_zeros((768, RANK)))

        def align(self, lengths, steps):
            forward = torch.arange(steps, device=device)[None, :]
            backward = (lengths[:, None] - 1 - forward).clamp_min(0)
            self.index = backward if arm == 'twin' else forward.expand_as(backward)

        def forward(self, inputs):
            h = linear(inputs, self.A).clamp_min(0.0 if arm == 'ff' else -math.inf)
            order = self.index.unsqueeze(-1).expand_as(h)
            return linear(h.gather(1, order), self.B)

    return Update()


def batch(torch, rows):
    x = torch.nn.utils.rnn.pad_sequence([r[0] for r in rows], batch_first=True)
    lengths = torch.tensor([len(r[0]) for r in rows], device=x.device)
    n = max(len(r[1]) for r in rows)
    tokens = torch.tensor([y + [1] * (n - len(y)) for _, y in rows], device=x.device)
    return x, lengths, tokens


def loss(torch, enc, weights, data, model):
    x, lengths, ids = data
    if model is not None:
        model.align(lengths, x.shape[1])
    memory = enc.memory_batch(weights, x, lengths, model)
    logits = enc.logits(weights, memory, lengths, ids)
    return torch.nn.functional.cross_entropy(logits.flatten(0, 1), ids[:, 1:].reshape(-1),
                                             ignore_index=1)


def evaluate(torch, enc, weights, dev, model):
    with torch.no_grad():
        value = sum(n * loss(torch, enc, weights, data, model) for data, n in dev)
        metric = float(value / sum(n for _, n in dev))
    check(math.isfinite(metric), 'Nonfinite development loss')
    return metric


def fit(torch, enc, weights, train, dev, arm, seed, steps):
    device = weights[PARAMETER].device
    model = adapter(torch, arm, seed, device)
    ema = adapter(torch, arm, seed, device).requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=.01, fused=True)
    best, factors, curve = None, None, []
    for step, ix in enumerate(plan([len(x) for x, _ in train], seed, steps), start=1):
        opt.zero_grad(set_to_none=True)
        value = loss(torch, enc, weights, batch(torch, [train[i] for i in ix]), model)
        value.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            for avg, p in zip(ema.parameters(), model.parameters(), strict=True):
                avg.lerp_(p, 1.0 - .8)
        if step % (steps // 4) == 0:
            metric = evaluate(torch, enc, weights, dev, ema)
            row = dict(step=step, dev_ce=metric)
            curve.append(row)
            if best is None or metric < best['dev_ce']:
                best = row
                if arm == 'lora':
                    factors = (ema.B.detach().clone(), ema.A.detach().clone())
    record = dict(arm=arm, seed=seed, curve=curve, best=best)
    print(arm, seed, best, flush=True)
    if factors is None:
        return record, None
    delta = factors[0] @ factors[1]
    check(torch.isfinite(delta).all() and delta.norm() > 0, 'Missing or invalid update')
    return record, delta


def run(torch, enc, flare, args):
    from safetensors.torch import save_file
    weights, _ = flare.load(args.checkpoint)
    check(enc.DOWN == PARAMETER and weights[PARAMETER].shape == (768, 3072), 'Wrong base layer')
    # Restore the stock tied output layer in the public decoder interface.
    weights['distilled.weight'] = weights['decoder.embed_tokens.weight']
    check(not any(p.requires_grad or p.is_inference() for p in weights.values()),
          'Need frozen full precision weights outside inference mode')
    groups = read(torch, args.features)
    train = groups['train']
    rows = sorted(groups['dev'], key=lambda row: len(row[0]))
    dev = []
    for start in range(0, len(rows), 24):
        chunk = rows[start:start+24]
        dev.append((batch(torch, chunk), sum(len(y)-1 for _, y in chunk)))
    frozen = evaluate(torch, enc, weights, dev, None)
    updates, runs = [], []
    for arm in ARMS:
        for seed in SEEDS:
            rec, delta = fit(torch, enc, weights, train, dev, arm, seed, args.steps)
            runs.append(rec)
            if delta is not None:
                updates.append(delta)
    metrics = {arm: mean(r['curve'][-1]['dev_ce'] for r in runs if r['arm'] == arm)
               for arm in ARMS}
    avg = torch.stack(updates).mean(0)
    check(torch.isfinite(avg).all() and avg.norm() > 0, 'Missing or invalid mean update')
    report = dict(parameter=PARAMETER, stock_sha256=flare.WEIGHTS, rank=RANK,
                  train=len(train), dev=len(rows), steps=args.steps, seeds=SEEDS,
                  frozen_ce=frozen, final_mean_ce=metrics, runs=runs)
    args.output.mkdir(parents=True, exist_ok=False)
    path = args.output / 'encoder.safetensors'
    save_file({'delta': avg.contiguous()}, str(path),
              metadata={'parameter': PARAMETER, 'stock_sha256': flare.WEIGHTS})
    with path.open('rb') as f:
        report['delta_sha256'] = hashlib.file_digest(f, 'sha256').hexdigest()
    with (args.output / 'encoder.json').open('x') as f:
        json.dump(report, f, indent=2, allow_nan=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path, help='Stock FLARE checkpoint_last.pt')
    parser.add_argument('features', type=Path, help='Directory containing train and dev shards')
    parser.add_argument('output', type=Path, help='A new directory')
    parser.add_argument('--steps', type=int, default=SCREEN, help='Steps per arm and seed, e.g. 4 for a smoke test')
    args = parser.parse_args()
    if args.output.exists() or not 4 <= args.steps <= SCREEN or args.steps % 4:
        parser.error('Use a new output directory and a multiple of four steps from 4 to 500')
    import torch
    if not torch.version.cuda or getattr(torch.version, 'hip', None) or not torch.cuda.is_available():
        parser.error('A CUDA build of PyTorch and an NVIDIA GPU are required')
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'work' / 'two'))
    from wsp.avola import learn_encoder
    from wsp.lips import flare
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    with torch.cuda.device(0):
        run(torch, learn_encoder, flare, args)


if __name__ == '__main__':
    main()
