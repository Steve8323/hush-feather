# Hush Feather setup

Use a fresh directory, Linux x86-64, Python 3.12 and an NVIDIA GPU. The reference environment used an L4 with 32 GiB of host memory allocated to the worker. Allow 20 GB free disk for the upstream checkpoint, a temporary visual copy, the fitted files and working space, plus space for Python and CUDA. The conversion uses more resources than steady-state recognition. We have not measured a minimum system configuration.

## 1. Choose the research kit or the source

For recognition, download [hush-feather-linux-nvidia.zip](https://github.com/Steve8323/hush-feather/releases/download/v1.0.0/hush-feather-linux-nvidia.zip) and its [SHA-256 file](https://github.com/Steve8323/hush-feather/releases/download/v1.0.0/hush-feather-linux-nvidia.zip.sha256) from the [v1.0.0 release](https://github.com/Steve8323/hush-feather/releases/tag/v1.0.0). Review the [model terms](MODEL-LICENSE.md) first. Place both files together and use a new directory.

```sh
sha256sum -c hush-feather-linux-nvidia.zip.sha256
mkdir hush-feather
unzip -q hush-feather-linux-nvidia.zip -d hush-feather
cd hush-feather
python3 -ESB verify.py --research
```

The kit includes all source files, adapted FLARE weights, the face branch, optional output layer, context editor, tokenizer, dictionary and license notices. To inspect the code and verify counts without any weights, use the [source ZIP](https://github.com/Steve8323/hush-feather/releases/download/v1.0.0/hush-feather-source.zip) or clone the tagged repository. Run `python3 -ESB verify.py` in that directory. A clean v1.0.0 source checkout can also accept just the eight payload files via `unzip -n /path/to/hush-feather-linux-nvidia.zip`. Verify the archive before extraction.

## 2. Install dependencies

Create an isolated environment. Install the CUDA builds of PyTorch 2.14.1 and torchvision 0.29.2 for your NVIDIA driver, then install the remaining packages. Some Linux images also require libgomp, libGL, libglib and EGL for tracking.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 -c 'import torch; print(torch.__version__, torch.cuda.get_device_name())'
```

## 3. Prepare the upstream visual reader

Follow [USR 2.0’s fine-tuned model table](https://github.com/ahaliassos/usr2/blob/e9e9c94e8d827efbb28e9a4b9d5d2d97a583b129/README.md#pretrained-models). Download the [high-resource, fine-tuned Huge checkpoint](https://drive.google.com/file/d/1LzFOTYu45zCLOHGVLQt7pMGjw6jmmo9Y/view?usp=sharing) under its upstream terms. The similarly named self-supervised checkpoint is incompatible. The input is 7,597,175,714 bytes with SHA-256 `42aef587d507aa390873b2744ffb3a306b37267fa88c803e6cb950112794d318`.

```sh
bash HUSH.sh prepare /absolute/path/usr2_huge.pth
bash HUSH.sh verify --model
```

The preparer checks the original bytes, loads the backbone strictly, drops audio-only modules and fits the visual weights to a five-bit grid. It only installs model/usr.zst if the compressed bytes match the measured reader. If a build differs, check the upstream checkpoint and the tested torch and zstandard versions before trying again. The script preserves the original and refuses to overwrite mismatched weights. Setup is a one-time step. You can keep the original on another drive.

## 4. Transcribe

[Prepare the tracking assets and video](VIDEO.md). Recognition accepts a single continuous minute of paired grayscale face and lip crops. Skip the first command if you already have matching uint8 arrays named lip and face with shape [1500, 96, 96] in one NPZ.

```sh
bash HUSH.sh video minute.mp4 crops.npz --assets tracking-assets
bash HUSH.sh read crops.npz --report report.json
```

Use a new path for each report. The field `text` is the selected transcription. Compare it to `visual` before editing. The optional `--head distilled` enables the experimental projection. The optional `--editor expanded` lets the editor consider four additional sets of visual predictions. The measured default uses `--head original --editor standard`. Source, model, environment and tracker assets are distinct. No API keys or network access are required after installation.
