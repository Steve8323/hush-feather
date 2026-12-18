# Training the visual encoder update

The default Feather reader inherits three low-rank changes to the last visual block of [FLARE Large](https://github.com/jxzhanggg/FLARE/tree/7c8f76c788a01f9270a3badfd2eeab45a979c44a). We averaged the updates and added the result to the original matrix before quantizing. The [optional projection experiment](TRAINING.md) came later and affects the decoder. The two experiments used different training partitions.

## How the update works

The [trainer](training/encoder.py) starts from cached visual activations after self-attention in block 17, counting from zero. It recomputes the temporal convolution and the second feedforward sublayer. The update targets `encoder.layers.17.mlp2.down_proj.weight`, a 768 by 3,072 matrix. For an input column vector `x`, the new output is `W x + B(A x)`. The residual connection applies the original 0.5 multiplier to this entire output. The update leaves the original matrix frozen during training.

Each fit trains 307,200 coefficients. The 80 by 3,072 matrix A starts with independent normal samples divided by the square root of 3,072. The 768 by 80 matrix B starts at zero. Training minimizes mean next-token cross-entropy through the frozen six-layer decoder, including the end token and ignoring right padding. The output embedding remains tied to the decoder input embedding.

We compared the linear update with two controls. One applies ReLU between the factors. The other reverses the time axis of the low-rank residual over valid frames only. Each uses the same seeds, parameter count, minibatch order and optimizer.

* Seeds were 11, 23 and 47. After shuffling, groups of up to 64 clips were sorted by length, divided into batches of up to eight, then the batches were shuffled.
* We used fused AdamW with learning rate 0.0003, weight decay 0.01 and gradient norm clipping at 1. The moving average kept 80% of its previous value per update.
* Development loss was evaluated on the moving average at steps 125, 250, 375 and 500. The best checkpoint for each linear update was at step 500. The final update was the mean of the three matrix products, each computed in FP32.

| Original L4 experiment | Mean development token cross-entropy |
|---|---:|
| Frozen checkpoint | 0.957207 |
| ReLU control | 0.897560 |
| Linear update | 0.897675 |
| Reversed residual | 0.905133 |

The linear update improved over the frozen model but narrowly missed the ReLU control. The planned 2,000-step runs did not proceed. The linear changes from the 500-step screen can fold into a single ordinary matrix. This table does not measure the change in final word errors attributable to the encoder.

## Data and overlap

The historical fit used 3,656 clips from 332 target speakers and 340 sessions of Meta's Seamless Interaction training split. Development used 226 clips from 24 target speakers and 23 sessions. The original split excluded matching target speakers, sessions and clip IDs between fit and development. It did not check every conversation partner.

Among the 22 Seamless evaluation minutes, no session ID or fitted target speaker matched the encoder training examples. However, three participants from three evaluation sessions appeared as conversation partners in other training sessions covering 20 clips. One of those participants was an evaluation target. We cannot resolve identities across the other 32 YouTube recordings and the training corpus. The later optional projection filter removed the 20 clips from its own fit. That filter cannot remove prior exposure from the inherited encoder. The portable trainer checks all supplied participants across train and development. Exclude external evaluation identities and sessions separately.

## Run with your own features

Use the NVIDIA installation in [BASE.md](BASE.md) and obtain the [original FLARE checkpoint](https://huggingface.co/Anony94/FLARE-checkpoints/blob/6187ad650dc1786a8efc8b6bfbee37bbf62c4b2e/exp_22_2_large/finetuned/checkpoints/checkpoint_last.pt) separately. The [loader](work/two/wsp/lips/flare.py) checks its SHA-256. The adapted compressed reader already contains the update. Applying another copy would change it.

Under each of `features/train/` and `features/dev/`, put one or more safetensors shards. Each shard has just one tensor named `features`, an FP32 matrix of shape `[total_frames, 768]` with unpadded clips concatenated in row order. Its metadata field `clips` is a JSON string containing the ordered list of records shown below. Give all speakers and partners stable pseudonyms. Keep identifiers and targets out of public repositories.

```json
[{"id":"clip-a","session":"session-a","people":["speaker-a","partner-a"],"frames":57,"tokens":[14,28,316]}]
```

Use the stock FLARE vocabulary. Supply token IDs 4 through 999 without start, end or padding tokens. The trainer adds token 2 at both sequence boundaries and pads with 1. The historical normalization expanded numbers and percentages, uppercased the text, converted curly apostrophes to straight ones, and kept letters and apostrophes. The tokenizer minimizes the number of pieces per word and then the sum of their indices. Exclude and track examples it cannot represent.

The following example creates one shard for a clip you are authorized to use. Run it from the repository root. Supply the original stock checkpoint, a short aligned video clip with matching uint8 face and lip arrays of shape `[T,96,96]` at 25 fps, and a matching normalized reference. Change the example IDs, text and filenames for each clip.

```python
import json
from pathlib import Path
import sys
import numpy as np
from safetensors.torch import save_file

sys.path.insert(0, str(Path("work/two").resolve()))
from wsp.avola import learn_encoder as enc
from wsp.lips import flare

weights, vocab = flare.load("checkpoint_last.pt")
with np.load("clip.npz", allow_pickle=False) as data:
    lip, face = data["lip"], data["face"]
    x = enc.cache_batch(weights, face[None], lip[None], [len(lip)])[0]
ids = enc.tokenize(vocab, "YOUR NORMALIZED REFERENCE")
if not ids:
    raise ValueError("No exact tokenization")
clips = [{"id": "clip-a", "session": "session-a",
          "people": ["speaker-a", "partner-a"], "frames": len(x), "tokens": ids}]
path = Path("features/train/clip-a.safetensors")
path.parent.mkdir(parents=True, exist_ok=True)
if path.exists():
    raise FileExistsError(path)
save_file({"features": x.contiguous()}, str(path), metadata={"clips": json.dumps(clips)})
```

From the repository root, check the interface and run a four-step smoke test for each arm and seed. Use a fresh output directory.

```sh
python3 -ESB -m unittest training.test_encoder
python3 -B training/encoder.py checkpoint_last.pt features smoke --steps 4
```

For a 500-step screen, use `python3 -B training/encoder.py checkpoint_last.pt features screen`. The script keeps all feature shards and the frozen checkpoint on the GPU. Training memory differs from the compressed inference footprint. Each run writes `encoder.json` with all development curves and `encoder.safetensors` containing the mean linear change under `delta`. To use it for a new research model, add the change once to the named stock matrix on CUDA before packing. The script does not modify any installed checkpoint.

The public code adapts the original training screen to external features using the included [visual block and decoder](work/two/wsp/avola/learn_encoder.py). The batch schedule was checked against the historical implementation. The portable command passed a four-step CUDA integration test on an L4 for all nine arm and seed combinations, with the pinned FLARE checkpoint and synthetic features. The test verifies a finite nonzero update of the expected shape. It does not repeat the original training run. Exact recreation also requires the same data, labels, crops, feature ordering, software and numerical settings. The trainer neither recreates the original data pipeline nor converts new updates into a verified Feather distribution. See [FLARE attribution](licenses/FLARE-MIT.txt) and the [model terms](MODEL-LICENSE.md).
