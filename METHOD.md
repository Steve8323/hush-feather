# What the numbers measure

## Inputs and overlap

All 54 minutes contain English speakers talking aloud. The recognizer receives two arrays of aligned grayscale frames per minute, one for the lips and one for the face. The comparison used the same pixels for all four systems. The public preparation helper handles one speaker and requires a continuous shot. The results say nothing about a specific camera distance, crowds, covert speech or deliberate silent mouthing.

The recordings came from 32 previously studied YouTube excerpts and 22 Seamless Interaction excerpts. Each minute has a different target speaker and session. The first 30 minutes informed the default choice. The other 24 speakers did not enter this choice, although we had examined these videos during earlier work. These are development measurements.

The original [encoder adaptation](ENCODER.md) used 3,656 training clips. Known training target IDs and session IDs did not match the 22 Seamless evaluation targets and sessions. Checking conversation partners as well shows a connection through 20 training clips to three evaluation sessions. One evaluation target appeared as a partner in other training footage. The [projection experiment](TRAINING.md) removed those clips and additional cross-partition matches, leaving 3,470 training clips. Identity overlap with YouTube and upstream pretraining data is unknown.

## Error counts

We normalize case, punctuation and numbers using the same English scoring procedure for each system, strip boundary apostrophes and exclude six filler forms. Whole-minute word error rate is 100 times the sum of substitutions, deletions and insertions divided by the reference word count. We checked each edit total against a second Levenshtein implementation. Rates in the table aggregate counts before rounding.

| System | Development, 4,665 words | Additional, 3,661 words | All 8,326 words | Errors |
|---|---:|---:|---:|---:|
| Pocket Plus | 14.58% | 16.55% | 15.45% | 1,286 |
| Nano 5 | 15.54% | 16.80% | 16.09% | 1,340 |
| Feather default | 15.54% | 16.80% | 16.09% | 1,340 |
| Feather with distilled projection | 15.69% | 16.91% | 16.23% | 1,351 |

The default had 820 substitutions, 287 deletions and 233 insertions. It trailed the larger Pocket Plus by 0.65 percentage points, with a paired 95% interval of +0.18 to +1.17. The optional projection changed WER by +0.13 points against the default, with a paired interval of −0.08 to +0.34. Neither interval accounts for repeated evaluation or model choice. Each of 20,000 draws resampled full minutes within panel and style, with the same indices for both systems.

To check counts, run `python3 -ESB intervals.py --check`. With NumPy installed, add `--resample` and omit the `S` flag to regenerate the bootstrap intervals. The [CSV](benchmarks.csv) links the different systems by anonymous minute number. The [measurement record](run.json) contains the summaries and confidence intervals. Replicating transcript-level scores from scratch requires the original footage, timing, preprocessing and reference words, which are excluded.

## Decisions and failure modes

The visual readers generate overlapping timed drafts, try different window widths, score each other’s proposals and check a reflected view. We align candidate words and possible gaps to one timeline. A compressed masked language model evaluates the surrounding text. The editor only considers changes backed by visual candidates.

The paired experiment reused matching pre-decoder inputs. The two FLARE projections performed separate beam decoding and scoring. The original projection made 1,418 errors before context correction and 1,340 after. Distillation reduced the first number to 1,407 but increased the second to 1,351. The change traded 11 fewer substitutions for six more deletions and 16 more insertions. Adding four more sources of candidate words saved one error for each projection on the combined panel.

Ten configurations combined two projection choices with five context rules. To change the original projection and standard rule, a candidate needed to save at least five errors over 30 development minutes while adding at most three in any one style. The best change saved two. The default therefore retains the original projection and standard editing.

## Time, memory and size

The historical comparison used a single NVIDIA L4 per worker. Small batches, shared cross-attention keys and values, and spatial tiles reduce temporary tensors. The two encoders stream 441 compressed matrices from 1,117,863,936 bytes of pinned host storage. The decoder stays resident, and RoBERTa moves onto the device for editing.

| Measurement | Observed value |
|---|---:|
| Nano 5 peak PyTorch allocation | 10.15 GB |
| Feather peak PyTorch allocation | 2.91 GB |
| Feather peak PyTorch reservation | 3.42 GB |
| Total device use sampled every 25 ms | 3.69 GB |
| Process host RAM in a separate cold replay | 10.43 GB |

The GPU samples include CUDA and other device use. Short spikes can escape sampling. These figures do not establish a 4 GB GPU minimum. The historical paired first pass took a median of 54.29 seconds with extra copying into a comparison cache. In standalone runs on three pilot minutes, the default took a median 55.49 seconds and the experimental variant took 53.07 seconds after loading. One additional cold default run took 90.91 seconds. These times exclude tracking and one-time weight preparation. They describe offline processing.

The earlier self-contained evaluation ZIP was 966,762,624 bytes. Model files including both output modes occupy 966,366,164 bytes. The public research kit includes the source and fitted research files. It builds a 543,746,696-byte USR file locally. The larger upstream USR download and tracker assets are separate from the prepared model.
