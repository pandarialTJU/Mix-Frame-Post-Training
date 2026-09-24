# Mix-Frame Post-Training (MFPT)

Official training-code release for **Supervised Post-training of Speech Foundation Models for Robust Adaptation in Speech Deepfake Detection** (Interspeech 2026). MFPT adapts **WavLM-Large** with localized cross-class waveform splices, frame-level supervision, and a final utterance-level detector.

中文简介：[README_zh.md](README_zh.md)。

Third-party weight and dataset terms are summarized in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

> **Status:** this repository contains the paper-aligned training implementation and a fully specified starting recipe. The paper does not state every optimizer/schedule/seed detail needed to reproduce an exact checkpoint; see [Reproducibility and known gaps](docs/REPRODUCTION.md#1-what-is-reported-recovered-or-chosen-here) before interpreting any run as a bit-exact reproduction.

## Paper and result

Paper: [arXiv:2606.25328](https://arxiv.org/abs/2606.25328) · [PDF](https://arxiv.org/pdf/2606.25328)

Reported single-model results without external data augmentation:

| Evaluation set | EER |
| --- | ---: |
| ASVspoof 5 Track 1 evaluation | 4.50% |
| ASVspoof 2021 LA evaluation (trained on ASVspoof 2019 LA) | 3.88% |
| ASVspoof 2021 DF evaluation (trained on ASVspoof 2019 LA) | 4.04% |

These are paper-reported numbers, not a claim that this code has already reproduced them. Dataset release versions, seeds, and several training details were not fully specified in the paper.

## Method at a glance

```text
WavLM-Large (16 kHz, 24 Transformer layers, 1024 hidden dimensions)
    ├─ Stage 1: opposite-class cut-and-paste + frame BCE; LoRA on Q/K/V and FFN
    └─ Stage 2: initialize from Stage 1; all-layer Attentive Merging + ECAPA-TDNN
```

For each 64,600-sample training crop, MFPT chooses a donor from the opposite class, replaces a random contiguous 10–30% segment, and labels each WavLM frame by the class at that frame's center. The frame classifier and LoRA adapters are trained with binary cross-entropy. The frame head is then discarded; the adapted WavLM is fine-tuned with the same LoRA adapters, Attentive Merging over all 24 Transformer layers, and an ECAPA-TDNN classifier using utterance-level cross-entropy. See [METHOD.md](docs/METHOD.md) for equations and implementation details.

## Quick start

The paper used 4 NVIDIA H200 GPUs with a global batch size of 256. The included config assumes 4 GPUs and 64 examples per GPU. PyTorch must be installed with a CUDA wheel compatible with the machine; for the paper's setup, CUDA 12.4 is a suitable starting point.

```bash
git clone https://github.com/pandarialTJU/Mix-Frame-Post-Training.git
cd Mix-Frame-Post-Training

# Recommended: create the pinned Conda environment (PyTorch 2.5.1 / CUDA 12.4).
conda env create -f environment.yml
conda activate mfpt
python -m pip install -e .

# Validate your own CSV manifests; no audio or model weights are distributed here.
python scripts/validate_manifest.py data/asv5_train.csv
python scripts/validate_manifest.py data/asv5_dev.csv

# Stage 1: supervised post-training on ASVspoof 5 train/dev.
torchrun --standalone --nnodes=1 --nproc_per_node=4 -m mfpt.train \
  --stage posttrain \
  --config configs/asvspoof5_to_asvspoof19la.yaml \
  --train-manifest data/asv5_train.csv \
  --valid-manifest data/asv5_dev.csv \
  --output-dir outputs/asv5_mfpt

# Stage 2: fine-tune on ASVspoof 2019 LA train/dev, initialized from Stage 1.
torchrun --standalone --nnodes=1 --nproc_per_node=4 -m mfpt.train \
  --stage finetune \
  --config configs/asvspoof5_to_asvspoof19la.yaml \
  --train-manifest data/asv19la_train.csv \
  --valid-manifest data/asv19la_dev.csv \
  --init-checkpoint outputs/asv5_mfpt/posttrain_best.pt \
  --output-dir outputs/asv19la_finetune

# Score a held-out evaluation manifest (for example, ASVspoof 2021 LA/DF).
python -m mfpt.evaluate \
  --checkpoint outputs/asv19la_finetune/finetune_best.pt \
  --manifest data/asv21la_eval.csv \
  --output outputs/asv21la_scores.csv
```

The first run downloads the pinned Microsoft WavLM-Large checkpoint from the [official Hugging Face model page](https://huggingface.co/microsoft/wavlm-large). To resume an interrupted stage, pass `--resume PATH_TO_STAGE_LAST.pt`. To use relative audio paths, either make them relative to the manifest directory or pass `--audio-root DIR`.

For a single GPU or smaller memory budget, lower `batch_size_per_gpu` in the YAML and increase `gradient_accumulation_steps` to retain an effective batch near 256. This changes per-device normalization/throughput behavior and should be recorded with the run.

## Data and licensing

This code release does **not** include ASVspoof audio, protocols, pretrained WavLM weights, or trained MFPT checkpoints. Obtain each dataset from its official organizers and follow their access, redistribution, and evaluation rules. The manifests use the format documented in [`manifests/README.md`](manifests/README.md). Checkpoint weights are fetched from Microsoft's `microsoft/wavlm-large` model repository; review its linked upstream license and terms separately from this repository's code license.

## Repository map

| Path | Purpose |
| --- | --- |
| `src/mfpt/model.py` | WavLM-Large + LoRA, frame head, Attentive Merging, ECAPA-TDNN |
| `src/mfpt/data.py` | audio loading/resampling, fixed-length crops, mix-frame construction and labels |
| `src/mfpt/train.py` | DDP post-training and downstream fine-tuning |
| `src/mfpt/evaluate.py` | checkpoint scoring and EER calculation |
| `configs/asvspoof5_to_asvspoof19la.yaml` | paper-aligned values plus clearly documented release defaults |
| `docs/METHOD.md` | method, model, objective and tensor shapes |
| `docs/REPRODUCTION.md` | setup, dataset manifests, commands, checkpoints, limitations |
| `CITATION.cff` | citation metadata |

The implementation's equal-error-rate utility is in src/mfpt/metrics.py; it interpolates ROC points and is also used for validation checkpoint selection.

## Citation

```bibtex
@article{pan2026mfpt,
  title   = {Supervised Post-training of Speech Foundation Models for Robust Adaptation in Speech Deepfake Detection},
  author  = {Pan, Zihan and Sailor, Hardik and Wu, Jinyang},
  journal = {arXiv preprint arXiv:2606.25328},
  year    = {2026}
}
```

Please also cite WavLM and the benchmark datasets when you use them. See [CONTRIBUTING.md](CONTRIBUTING.md) for code changes and [LICENSE](LICENSE) for this repository's code license.
