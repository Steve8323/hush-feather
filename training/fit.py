"""Fit and compare Feather's experimental output projections on an NVIDIA GPU.

The caller supplies frozen student states and teacher logits. TRAINING.md
defines the feature format. This script never reads video or transcripts.
"""
import argparse
import hashlib
import json
from pathlib import Path


WIDTH = 768
VOCAB = 1000
TEMPERATURE = 1.5
RIDGE = 0.15
SEEDS = (7, 23, 71)
SPLITS = ('train', 'dev', 'validation')


def check(value, message):
    if not value:
        raise ValueError(message)


def identifier(value):
    return isinstance(value, str) and value.strip() == value and bool(value)


def check_split(clips, split, owners, seen):
    """Reject participant or session overlap, including conversation partners."""
    check(split in SPLITS and isinstance(clips, list) and clips, 'Empty or unknown split')
    fields = {'id', 'session', 'people', 'lengths'}
    if split != 'train':
        fields.add('costs')
    for clip in clips:
        check(isinstance(clip, dict) and set(clip) == fields, 'Incorrect clip metadata')
        check(identifier(clip['id']) and clip['id'] not in seen, 'Duplicate or invalid clip ID')
        seen.add(clip['id'])
        people = clip['people']
        check(isinstance(people, list) and people and all(map(identifier, people))
              and len(set(people)) == len(people), 'Invalid participant IDs')
        check(identifier(clip['session']), 'Invalid session ID')
        for key in [('session', clip['session']), *(('person', p) for p in people)]:
            check(owners.setdefault(key, split) == split, 'Participant or session in multiple splits')
        lengths = clip['lengths']
        check(isinstance(lengths, list) and 1 <= len(lengths) <= 8 and
              all(type(x) is int and x > 0 for x in lengths), 'Invalid candidate lengths')
        if split != 'train':
            costs = clip['costs']
            check(isinstance(costs, list) and len(costs) == len(lengths) and
                  all(type(x) is int and x >= 0 for x in costs), 'Invalid edit counts')


def manifest(root, safe_open):
    """Check every shard before fitting. The headers contain no features."""
    owners, seen, files = {}, set(), {}
    for split in SPLITS:
        shards = sorted((root / split).glob('*.safetensors'))
        check(shards, f'Missing shards in {split}')
        files[split] = []
        for path in shards:
            with safe_open(str(path), framework='pt', device=0) as f:
                meta = (f.metadata() or {}).get('clips')
                check(meta is not None, 'Missing clips metadata')
                clips = json.loads(meta)
                check_split(clips, split, owners, seen)
                rows = sum(sum(clip['lengths']) for clip in clips)
                shapes = {'student': [rows, WIDTH], 'teacher': [rows, VOCAB], 'labels': [rows]}
                check(set(f.keys()) == set(shapes), 'Incorrect feature names')
                for k, shape in shapes.items():
                    check(list(f.get_slice(k).get_shape()) == shape, f'Wrong shape for {k}')
            files[split].append((path, clips))
    return files


def inputs(torch, safe_open, shards):
    for path, clips in shards:
        with safe_open(str(path), framework='pt', device=0) as f:
            check(json.loads(f.metadata()['clips']) == clips, 'Shard metadata changed')
            x, t, y = (f.get_tensor(k) for k in ('student', 'teacher', 'labels'))
        check(x.is_cuda and t.is_cuda and y.is_cuda, 'CUDA tensors required')
        check(x.dtype == t.dtype == torch.float32 and y.dtype == torch.int64, 'Incorrect dtype')
        check(torch.isfinite(x).all() and torch.isfinite(t).all(), 'Nonfinite inputs')
        lengths = [n for c in clips for n in c['lengths']]
        size = sum(lengths)
        check(x.shape == (size, WIDTH) and t.shape == (size, VOCAB) and y.shape == (size,),
              'Inconsistent feature shapes')
        end = torch.zeros_like(y, dtype=torch.bool)
        end[torch.tensor(lengths, device=y.device).cumsum(0) - 1] = True
        check(((y >= 0) & (y < VOCAB) & (y != 1) & ((y == 2) == end)).all(),
              'Check vocabulary, padding and end-of-sequence labels')
        yield Batch(torch, clips, x, t, y, lengths)


class Batch:
    """One row per next-token prediction. Paths and clips are contiguous."""

    def __init__(self, torch, clips, x, teacher, labels, lengths):
        self.torch = torch
        self.clips, self.x, self.teacher, self.labels = clips, x, teacher, labels
        self.lengths = lengths
        self.counts = [len(c['lengths']) for c in clips]
        self.length = torch.tensor(lengths, device=x.device)
        self.owner = torch.tensor([i for i, n in enumerate(self.counts) for _ in range(n)],
                                  device=x.device)
        self.place = torch.tensor([j for n in self.counts for j in range(n)], device=x.device)
        self.grid_shape = (len(clips), 8)
        self.norm = self.grid(self.length, 1)[self.owner, 0].float() / self.length
        self.scores = self.score(teacher)
        self.probs = (self.scores / TEMPERATURE).softmax(-1)
        self.winner = self.scores.argmax(-1)

    def grid(self, vector, pad):
        data = vector.new_full(self.grid_shape, pad)
        data[self.owner, self.place] = vector
        return data

    def score(self, logits):
        # A clip's first path sets the scale for its other candidates.
        token = logits.log_softmax(-1).gather(1, self.labels[:, None]).flatten()
        chunks = token.split(self.lengths)
        padded = self.torch.nn.utils.rnn.pad_sequence(chunks, batch_first=True)
        return self.grid(padded.sum(1) * self.norm, -1e9)

    def weights(self, mass, include):
        per_path = mass[self.owner, self.place] * include[self.owner] / self.length
        return self.torch.repeat_interleave(per_path, self.length, output_size=len(self.x))


def fit(torch, base, batches):
    generators = {str(i): torch.Generator(device=base.device).manual_seed(i) for i in SEEDS}
    accum = {name + suffix: base.new_zeros((WIDTH, WIDTH + VOCAB))
             for suffix in ('', *generators) for name in ('soft', 'hard')}
    counts = dict(clips=0, paths=0, pieces=0)
    for b in batches:
        x = b.x
        residual = b.teacher - x @ base.T
        residual -= residual.mean(1, keepdim=True)
        joint = torch.cat((x, residual), dim=1)
        masks = {'': torch.ones(len(b.clips), device=x.device, dtype=torch.bool)}
        for suffix, gen in generators.items():
            masks[suffix] = torch.rand(len(b.clips), generator=gen, device=x.device) < 0.8
        one_best = torch.nn.functional.one_hot(b.winner, 8).float()
        for suffix, mask in masks.items():
            for name, mass in [('soft', b.probs), ('hard', one_best)]:
                weights = b.weights(mass, mask)
                accum[name + suffix].addmm_(x.T, joint * weights[:, None])
        counts['clips'] += len(b.clips)
        counts['paths'] += len(b.lengths)
        counts['pieces'] += len(b.x)
    heads = {'base': base}
    for name, matrix in accum.items():
        gram = matrix[:, :WIDTH]
        gram = (gram + gram.T) * 0.5
        check(gram.diagonal().sum() > 0, f'No signal for {name}. Check training set size.')
        gram.diagonal().add_(RIDGE * gram.diagonal().mean().clamp_min(1e-7))
        update = torch.linalg.solve(gram, matrix[:, WIDTH:]).T.contiguous()
        heads[name] = base + update
        check(torch.isfinite(heads[name]).all(), 'Nonfinite output weights')
    return heads, counts


def evaluate(torch, heads, batches):
    total = {key: heads['base'].new_zeros((4,), dtype=torch.float64) for key in heads}
    nclips = npieces = 0
    teacher_errors = 0
    for b in batches:
        cost = torch.tensor([v for clip in b.clips for v in clip['costs']], device=b.x.device)
        errors = b.grid(cost, 0)
        teacher_errors += int(errors.gather(1, b.winner[:, None]).sum())
        nclips += len(b.clips)
        npieces += len(b.x)
        log_teacher = b.teacher.log_softmax(-1)
        log_path = b.probs.clamp_min(1e-30).log()
        for name, weight in heads.items():
            logits = b.x @ weight.T
            scores = b.score(logits)
            winner = scores.argmax(-1)
            kl = (b.probs * (log_path - (scores / TEMPERATURE).log_softmax(-1))).sum()
            token_kl = (b.teacher.softmax(-1) * (log_teacher - logits.log_softmax(-1))).sum()
            total[name] += torch.stack((kl.double(), (winner == b.winner).sum().double(),
                                        errors.gather(1, winner[:, None]).sum().double(), token_kl.double()))
    arms = {}
    for name, values in total.items():
        kl, agree, errors, token_kl = values.tolist()
        arms[name] = dict(path_kl=kl / nclips, teacher_top=int(agree), word_errors=int(errors),
                          token_kl=token_kl / npieces)
    return dict(clips=nclips, teacher_errors=teacher_errors, arms=arms)


def gate(report):
    for split in ('dev', 'validation'):
        arms = report[split]['arms']
        if not all(arms[k]['path_kl'] < arms['base']['path_kl']
                   for k in ['soft', *(f'soft{i}' for i in SEEDS)]):
            return False
        if not arms['soft']['path_kl'] < arms['hard']['path_kl']:
            return False
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('features', type=Path, help='Feature directory containing base.safetensors and splits')
    parser.add_argument('output', type=Path, help='New output directory')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Choose a new output directory')
    import torch
    if not torch.version.cuda or torch.version.hip or not torch.cuda.is_available():
        parser.error('A CUDA build of PyTorch and an NVIDIA GPU are required')
    from safetensors import safe_open
    with torch.cuda.device(0), torch.no_grad():
        torch.set_float32_matmul_precision('highest')
        files = manifest(args.features, safe_open)
        with safe_open(str(args.features / 'base.safetensors'), framework='pt', device=0) as f:
            base = f.get_tensor('weight')
        check(base.is_cuda and base.shape == (VOCAB, WIDTH) and base.dtype == torch.float32
              and torch.isfinite(base).all(), 'Invalid base projection')
        heads, counts = fit(torch, base, inputs(torch, safe_open, files['train']))
        result = dict(train=counts, gpu=torch.cuda.get_device_name(), seeds=SEEDS,
                      temperature=TEMPERATURE, ridge=RIDGE)
        for split in ('dev', 'validation'):
            result[split] = evaluate(torch, heads, inputs(torch, safe_open, files[split]))
        result['passed'] = gate(result)
        record = json.dumps(result, indent=2, allow_nan=False) + '\n'
        args.output.mkdir(parents=True, exist_ok=False)
        path = args.output / 'head.pt'
        with path.open('xb') as out:
            torch.save({'weight': heads['soft'].cpu()}, out)
        with (args.output / 'fit.json').open('x') as out:
            out.write(record)
        with (args.output / 'head.json').open('x') as out:
            json.dump({'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                       'source': hashlib.sha256(record.encode()).hexdigest()}, out, indent=2)
        print(record, end='')


if __name__ == '__main__':
    main()
