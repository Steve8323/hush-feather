# Hush Feather

[Source ZIP](https://github.com/Steve8323/hush-feather/releases/download/v1.0.0/hush-feather-source.zip) · [Research kit (423 MB)](https://github.com/Steve8323/hush-feather/releases/download/v1.0.0/hush-feather-linux-nvidia.zip) · [Installation](BASE.md) · [Project page](https://stevehou.com/work/hush-feather)

Hush Feather transcribes a minute of English video on an NVIDIA GPU. It tracks one speaker, reads their mouth and face, and uses the surrounding words to resolve ambiguous movements. It never decodes audio. Once set up, it runs offline.

On 54 previously studied minutes of video, it made **1,340 word errors in 8,326 words (16.09% WER)**. The speakers spoke aloud. We have no equivalent result for intentional silent mouthing. Accuracy varies substantially between public addresses and conversations.

## Run one minute

Use Linux, Python 3.12 and CUDA PyTorch. [Set up the research weights and USR checkpoint](BASE.md), then [install the three tracking files](VIDEO.md). From the source root, run the following commands on a steady 25 fps shot of one consenting speaker.

```sh
bash HUSH.sh prepare /path/to/usr2_huge.pth
bash HUSH.sh verify --model
bash HUSH.sh video minute.mp4 crops.npz --assets tracking-assets
bash HUSH.sh read crops.npz --report report.json
```

The last command prints the transcript. The report contains the visual draft, the edited version and memory counters. Keep the crops and report private. A fluent guess can be wrong. Check names, numbers and negations with the speaker before quoting them.

**The source is open under MIT with third-party notices. The fitted research weights have separate noncommercial terms.** The research kit includes the same source and the fitted FLARE and RoBERTa files. The USR 2.0 Huge checkpoint comes directly from its authors. The release omits it and the face tracker assets. See [model terms](MODEL-LICENSE.md), [credits](ATTRIBUTION.md) and [notices](NOTICE.md).

## Results

| Speech | Minutes | Reference words | Errors | WER |
|---|---:|---:|---:|---:|
| Public addresses | 16 | 2,366 | 199 | 8.41% |
| Monologues | 16 | 2,686 | 343 | 12.77% |
| Conversations | 22 | 3,274 | 798 | 24.37% |
| **All clips** | **54** | **8,326** | **1,340** | **16.09%** |

Using the same pixels, the larger Pocket Plus reader scored 15.45%. Feather matched its predecessor Nano 5’s word error count on all 54 clips, although two text strings changed. These clips informed earlier design decisions. The [method](METHOD.md) documents training overlap and uncertainty.

Feather cut peak PyTorch allocation on an NVIDIA L4 from 10.15 GB to **2.91 GB**. Total sampled GPU use reached **3.69 GB**. A separate cold replay reached 10.43 GB of host RAM. An independent three-clip pilot took a median 55.49 seconds per minute of video with frames already aligned and the model loaded. Memory and runtime during setup are separate.

The release check rebuilt the USR visual file from the upstream checkpoint on an L4, then ran one real video through tracking and both output modes. Both crops and the intermediate and final transcripts matched the saved results. Read the [verification record](VALIDATION.md) for scope.

## What to inspect

* [Video preparation](prepare_video.py) turns a local minute into paired mouth and face crops.
* [Recognition](work/compact/feather_read.py) pages encoder weights, runs both readers, then moves the context model onto the GPU.
* [Alternatives](work/compact/feather_alt.py) aligns competitors in time. [Word selection](work/compact/reach_final.py) checks candidate support and context.
* [Encoder training](ENCODER.md) covers the three rank-80 updates used by the default reader. [Projection training](TRAINING.md) describes the optional experimental output projection. The original projection remains the default because it made fewer errors after text correction.
* [Per-minute counts](benchmarks.csv) and [run data](run.json) contain no clips or transcripts. From a checkout, run `python3 -ESB verify.py` and `python3 -ESB -m unittest` to check the source and published counts without a GPU.
