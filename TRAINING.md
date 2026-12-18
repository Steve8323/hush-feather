# Fitting the optional output layer

**The default Feather reader keeps its original output projection.** We fitted a second projection to test whether matching an eight-bit teacher's predictions could improve a five-bit reader. The new projection reduced errors before context correction but increased them afterward. The [training script](training/fit.py) lets you repeat that experiment with your own decoder features. Running it produces a new experimental projection.

For the earlier visual encoder fit and its different speaker exclusions, see [Encoder training](ENCODER.md).

## What the original run measured

We used the FLARE component of Pocket Plus as the teacher and the FLARE component of Nano 5 as the student. Both received identical cached video features immediately before the last encoder block's final operations. Each completed that block and decoded the same set of up to eight candidate sequences per clip. Only the student output projection changed. The student kept its original embeddings for token inputs.

From the official training split of Meta's Seamless Interaction dataset, our own partitions contained 3,470 fit clips from 309 target speakers, 222 development clips and 460 validation clips. Filtering removed 190 clips by excluding sessions with participants in higher-priority partitions, including conversation partners. The order was evaluation, validation, development, then training. The participant check covered 22 evaluation videos from Seamless Interaction. We lacked a cross-dataset identity mapping for the other 32 evaluation videos. Pretraining overlap is unknown.

The fit used 27,738 candidate sequences and 497,855 next-token positions, counting repeated prefixes. Each evaluation clip had a fixed list of choices. KL measures how closely the candidate probabilities match the teacher's, with lower values indicating closer agreement. Word errors count the edits in the student's top choice.

| Split | Training target | Mean path KL | Same top choice as teacher | Word errors |
|---|---|---:|---:|---:|
| Development | Original projection | 0.003241 | 207/222 | 987 |
| Development | Teacher's favorite path | 0.001928 | 212/222 | 987 |
| Development | All paths | 0.001932 | 211/222 | 989 |
| Validation | Original projection | 0.003150 | 418/460 | 2,047 |
| Validation | Teacher's favorite path | 0.001767 | 431/460 | 2,044 |
| Validation | All paths | 0.001760 | 432/460 | 2,044 |

All-path training missed the required improvement over favorite-path training on development KL. In the separate 54-minute video comparison, we used the new projection for both beam search and scoring competing sequences. Visual errors fell from 1,418 to 1,407. After the same context editor, errors rose from 1,340 to 1,351 on 8,326 reference words. The shorter experiment above measures ranking within fixed candidate lists. It cannot capture changes to which words survive beam search.

## Training objective

For each candidate path of length `L`, sum the teacher's log probabilities of its next tokens. Multiply by `L_first / L`, where `L_first` is the length of the first candidate in that clip. Take a softmax over these scores at temperature 1.5. Each prefix within a path receives weight `p(path) / L`. The control assigns the entire clip's mass to the teacher's favorite path. Both targets preserve the distribution across the full vocabulary at each selected position.

For a matrix `X` of student states, teacher logits `T`, initial student projection `E` and diagonal prefix weights `D`, the code computes a regularized least-squares update in FP32.

```text
R      = T - X Eᵀ
R      = R - row_mean(R)
G      = Xᵀ D X
lambda = 0.15 * max(mean(diag(G)), 1e-7)
W      = E + solve(G + lambda I, Xᵀ D R)ᵀ
```

The script accumulates the normal equations one shard at a time. The output layer has 768,000 coefficients. Both fits run on the full training partition and on three matched random 80% subsets of clips with seeds 7, 23 and 71. The subsets overlap. Shard order and batch sizes affect the random draws. The original run used batches of up to 16 clips. A very small dataset may leave a subset empty, in which case the fit stops.

## Preparing your features

Use data and models you have permission to process. Supply the original student output weight and three directories of feature shards. Each shard is one batch. The program reads shards in filename order.

```text
features/
  base.safetensors
  train/0000.safetensors
  dev/0000.safetensors
  validation/0000.safetensors
```

The base file contains a single FP32 tensor named `weight` with shape `[1000, 768]`. The two decoders must use identical vocabulary order and tokenization. Use one to eight ordered candidate sequences per clip. With token IDs `[a, b]`, feed `[2, a, b]` to each causal decoder and score labels `[a, b, 2]`. Include the final end token 2 in the length and omit padding 1. Concatenate rows in clip order, then path order, then token order.

For `N` total active next-token positions, each shard contains exactly three tensors.

| Name | Type and shape | Contents |
|---|---|---|
| `student` | FP32 `[N, 768]` | Final normalized decoder states immediately before the output projection |
| `teacher` | FP32 `[N, 1000]` | Raw next-token logits for the same positions |
| `labels` | int64 `[N]` | Token IDs along candidate paths, including each final end token |

Store the ordered clip list as a JSON string in the safetensors metadata field `clips`. For example, a training shard with five rows and two paths for one clip can be written from aligned tensors as follows.

```python
import json
from safetensors.torch import save_file

clips = [{"id": "clip-a", "session": "session-a",
          "people": ["speaker-a", "partner-a"], "lengths": [3, 2]}]
save_file({"student": states.contiguous(), "teacher": logits.contiguous(),
           "labels": labels.contiguous()}, "features/train/0000.safetensors",
          metadata={"clips": json.dumps(clips)})
```

Use consistent pseudonymous identifiers everywhere. Include every participant in the session. Development and validation records also require a `costs` list of integer word edit counts in path order, for example `[1, 0]`. The fit rejects these costs on training rows. It checks all supplied shards for duplicate clip IDs and participant or session overlap across splits. Exclude any external benchmark participants before preparing shards.

The script cannot detect future information already encoded into the supplied features. Check causal alignment when extracting them. In the original experiment, varying the suffix of the first training batch produced zero change in the first student hidden state.

## Running the fit

Use Python 3.12 with CUDA PyTorch and safetensors on an NVIDIA GPU. The original experiment ran on an L4. Choose a new directory for the results.

```sh
python3 -B training/fit.py features fitted
```

The output files are `head.pt` containing the all-path projection under `weight`, `fit.json` with both comparisons and the subset results, and `head.json` with the projection and fit-report digests. The script saves the experimental head even if the comparison fails. It leaves the default reader unchanged. In both splits, `passed` requires the all-path fit and each of its subsets to beat the original projection on path KL, and the full all-path fit to beat favorite-path training on that metric. Check word errors on new videos before deploying a changed projection.

The historical numbers came from a CUDA run with in-memory teacher and student features. This source version accepts exported features instead. The structural tests cover metadata, split checks, dimensions and the decision rule. A separate L4 integration test used synthetic feature shards and produced a finite 1,000 by 768 projection. This validates the interface only. Run them from the repository root with `python3 -SB -m unittest training.test_fit`.

The script covers only this optional projection. Exact reproduction also needs the same upstream weights, adaptation and quantization steps, video preprocessing, recordings, candidate banks, feature extraction and ordering. This training directory includes none of those inputs. It does not retrain the visual encoders or the language editor.
