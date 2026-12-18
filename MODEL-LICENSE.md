# Terms for the research weights

This release separates the source code and the fitted files. The MIT license in this repository covers Steven Hou’s original code. It does not grant rights to the entire model. The combined Linux/NVIDIA research kit is for noncommercial use.

| Component | Origin and changes | Terms |
|---|---|---|
| model/flare.zst and model/face.zst | [FLARE](https://huggingface.co/Anony94/FLARE-checkpoints) by Jing-Xuan Zhang and collaborators. The visual branch incorporates three averaged encoder updates. Both branches use compressed representations. | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) |
| head.pt | Optional alternative output projection based on the FLARE embedding and fitted to eight-bit FLARE predictions. | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) |
| model/lm.zst, config.json and tokenizer.json in model/ | [RoBERTa Large](https://huggingface.co/FacebookAI/roberta-large/tree/722cf37b1afa9454edce342e7895e588b6ff1d59), compressed for local masked scoring. | [MIT notice](licenses/RoBERTa-MIT.txt) |
| model/cmudict.dict | Carnegie Mellon Pronouncing Dictionary, used for comparing possible mouth shapes. | The dictionary’s own notice is included in model/LICENSE in the research ZIP. |
| model/usr.zst | Derived locally from the separately obtained [USR 2.0 Huge checkpoint](https://github.com/ahaliassos/usr2#pretrained-models) by removing audio branches and compressing the visual tensors. | Excluded from both downloads. The [MIT notice](licenses/USR2-MIT.txt) applies to the code. We found no distinct grant for redistribution of the linked Google Drive weights. Confirm upstream terms for your intended use. |

Steven Hou offers his contributions to the FLARE-derived fitted weights under [Creative Commons Attribution-NonCommercial 4.0 International](https://creativecommons.org/licenses/by-nc/4.0/legalcode.en). Adaptation and projection fitting used [Seamless Interaction](https://huggingface.co/datasets/facebook/seamless-interaction), also under CC BY-NC 4.0. Preserve author credits, license links, relevant notices and an indication of changes when sharing these components. Obtain separate permission for commercial uses of the restricted material.

The research ZIP contains no USR weights, videos, recordings, reference transcripts or tracking models. The source includes [credits](ATTRIBUTION.md) and [notices](NOTICE.md). Retain these with any distribution and respect the separate [tracker terms](VIDEO.md). No creator or institution endorses this project.
