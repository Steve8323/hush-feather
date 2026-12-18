"""Low-memory NVIDIA inference on Nano 5, with an optional distilled output projection."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from functools import lru_cache
from collections.abc import MutableMapping
import json, os, time, sys, threading
from nano_read import visual, pack, nano_codec, nano_lm, mg, decide
import feather_usr, feather_alt


class Monitor:
    """Sample device-wide used memory independently of the PyTorch allocator."""

    def __init__(self, torch):
        self.torch = torch
        self.done = threading.Event()
        self.samples = 0
        self.peak = 0
        self.failure = None

    def sample(self):
        # CUDA driver call on the existing context. Count other allocations on the same device too.
        free, total = self.torch.cuda.mem_get_info()
        self.peak = max(self.peak, total - free)
        self.samples += 1
        return total - free

    def run(self):
        try:
            self.torch.cuda.set_device(self.dev)
            while not self.done.wait(0.025):
                self.sample()
        except Exception as err:
            self.failure = str(err)

    def __enter__(self):
        c = self.torch.cuda
        self.dev = c.current_device()
        self.start = self.sample()
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *a):
        self.done.set()
        self.thread.join()


class Flare(MutableMapping):
    def __init__(self, folder, info):
        import torch

        path = folder / "flare.zst"
        meta = info["flare"]
        assert path.stat().st_size == meta["bytes"] and pack.digest(path) == meta["sha256"]
        d = nano_codec.load_state(path)
        self.symbols = d["extra"]["vocab"]
        self.raw = {}
        self.tiles = {}
        self.device = torch.device("cuda", torch.cuda.current_device())
        for k, v in d["packed"].items():
            if v[0] == "q5" and k.startswith("encoder."):
                slab = feather_usr._page(torch, v, "host", self.device, True)
                assert torch.equal(
                    feather_usr._unpack(torch, slab, v[1], self.device), nano_codec.expand(v)
                )
                self.tiles[k] = (slab, v[1])
            else:
                self.raw[k] = nano_codec.expand(v)
        assert len(self) == meta["tensors"]

    def __iter__(self):
        return iter([*self.raw, *self.tiles])

    def __len__(self):
        return len(self.raw) + len(self.tiles)

    def __getitem__(self, k):
        if k in self.raw:
            return self.raw[k]
        import torch

        slab, shape = self.tiles[k]
        return feather_usr._unpack(torch, slab, shape, self.device)

    def __setitem__(self, k, v):
        if k in self.tiles:
            raise ValueError(k)
        self.raw[k] = v

    def __delitem__(self, k):
        del self.raw[k]


def editor(folder):
    from pocket_phrase import classes
    from tokenizers import Tokenizer

    cls, config = classes("roberta")
    model = cls(config.from_json_file(str(folder / "config.json"))).half().eval()
    state = nano_codec.load_state(folder / "lm.zst")["packed"]
    for k, x in model.named_parameters():
        v = nano_codec.expand(state.pop(k))
        assert v.shape == x.shape
        x.copy_(v.half().cpu())
        del v
    assert not state
    return model, Tokenizer.from_file(str(folder / "tokenizer.json"))


def load(folder, code, tmp, info):
    live, fw, rev, search, pair, fusion = pack.backends()
    model, vocab, stats = feather_usr.load(folder, code, tmp, info, decoder="full")
    tuned = Flare(folder, info)
    stats["flare_pages"] = len(tuned.tiles)
    stats["flare_host_bytes"] = sum(z.numel() for z, s in tuned.tiles.values())
    reader = SimpleNamespace(
        _load_flare=lambda: None,
        fw=fw,
        rev=rev,
        search=search,
        pair=pair,
        fusion=fusion,
        model=model,
        vocab=vocab,
        tokenize=rev.tokenizer(vocab),
        tuned=tuned,
        symbols=tuned.symbols,
    )
    return reader, stats


def recognize(folder, code, pin, samples, head=None):
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    torch = pack.require_gpu()
    torch.manual_seed(27)
    if pack.digest(folder / "manifest.json") != pin:
        raise ValueError("Wrong pack")
    info = json.loads((folder / "manifest.json").read_bytes())
    for n, h in info["editor"].items():
        if pack.digest(folder / n) != h:
            raise ValueError("Wrong editor file")
    mg.hc._distance = lru_cache(8192)(mg.hc._distance)
    cuda = torch.cuda
    cuda.reset_peak_memory_stats()
    with TemporaryDirectory() as tmp, torch.no_grad(), Monitor(torch) as mon:
        start = time.monotonic()
        model, tok = editor(folder)
        cuda.empty_cache()
        reader, init = load(folder, code, Path(tmp), info)
        if head:
            from feather_head import install

            install(reader, head)
        else:
            reader.tuned["distilled.weight"] = reader.tuned["decoder.embed_tokens.weight"]
        side, _ = nano_codec.restore(folder / "face.zst", info["face"])
        side = {k: v.float() for k, v in side.items()}
        cuda.synchronize()
        init.update(
            seconds=time.monotonic() - start,
            peak=cuda.max_memory_allocated(),
            reserved=cuda.max_memory_reserved(),
        )
        print("Reader loaded", init, file=sys.stderr, flush=True)
        for key, lip, face, audit in samples:
            t = time.monotonic()
            cuda.empty_cache()
            cuda.reset_peak_memory_stats()
            row, other, more = visual(reader, side, lip, face)
            cuda.synchronize()
            vision = cuda.max_memory_allocated()
            cuda.empty_cache()
            model.cuda()
            _, stats = nano_lm.infer({"minute": row}, folder, "roberta", model, tok)
            original = decide(row, other)
            expanded = feather_alt.enrich(row, more)
            nano_lm.infer({"minute": expanded}, folder, "roberta", model, tok)
            extended = feather_alt.reduce(expanded, other, 1.0)
            text = original
            model.cpu()
            cuda.synchronize()
            mon.sample()
            if mon.failure:
                raise RuntimeError(mon.failure)
            stats.update(
                seconds_total=time.monotonic() - t,
                gpu=cuda.get_device_name(),
                peak=cuda.max_memory_allocated(),
                visual_bytes=vision,
                reserved=cuda.max_memory_reserved(),
                init=init,
                device_start=mon.start,
                device_peak_including_load=mon.peak,
                device_samples=mon.samples,
            )
            print("Peak", stats["peak"], stats["reserved"], mon.peak, flush=True, file=sys.stderr)
            yield key, dict(
                visual=row["anchor"],
                text=text,
                extended=extended,
                stats=stats,
                audit=audit,
                trace=[expanded, other],
            )
