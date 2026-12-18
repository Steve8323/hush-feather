# Verification on 18 December 2026

The checks distinguish the historical evaluation from new release tests. All model execution used NVIDIA L4 GPUs.

## From an upstream checkpoint to a transcript

A new Linux environment received the source, the eight fitted files in the research kit, the three separately supplied tracker files and the original high-resource USR checkpoint. The reader had no saved candidates, predictions or reference words. The test harness compared output digests after each run. The 1,037-tensor converted USR visual file reproduced the exact SHA-256 in [MODEL.sha256](MODEL.sha256) and occupied 543,746,696 bytes.

For one real video from the previous comparison, the public tracking command reproduced both sets of 1,500 grayscale crops byte for byte. Separate offline processes reproduced the saved visual draft, standard edit, expanded edit and selected text with both the original and distilled projections. This is a one-video integration check. The 54-minute WER table uses the previously recorded comparisons, with no second benchmark claim for the packaging run.

## Training

The exported projection fitter completed a synthetic test with 18 training, four development and four validation examples. A separate four-step test exercised the encoder script with the original FLARE checkpoint, synthetic features and labels, all three update types and three seeds. It produced a finite nonzero 768 by 3,072 update. The tests cover file formats and execution. Recreating the original learned weights still requires the historical training data and preprocessing.

## Checks available without a GPU

From the source root on Python 3.12, run the following commands.

```sh
python3 -ESB verify.py
python3 -ESB -m unittest
```

The first command checks source SHA-256 records and recomputes the summaries from anonymous error counts. The tests cover file handling, tamper rejection, video clocks, missing landmarks, split separation, schedules and arithmetic. For a fresh replay of the 36 paired intervals, use `python3 -EB intervals.py --check --resample` with NumPy installed. To verify all fitted files before or after local USR conversion, use `bash HUSH.sh verify --research` or `bash HUSH.sh verify --model` respectively.
