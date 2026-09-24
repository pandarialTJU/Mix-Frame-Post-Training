# Reproduction guide

This recipe is intended to let another lab run the same MFPT stages without access to the original workstation. It avoids machine-specific absolute paths and does not redistribute restricted datasets or model weights.

## 1. What is reported, recovered, or chosen here

The paper is the authority for the scientific recipe. Some values needed for a literal training command are not printed in the paper. The repository records the source of every default so users can change it without mistaking it for a published value.

| Setting | Paper | Recovered local implementation/config | Release config |
| --- | --- | --- | --- |
| SSL encoder | WavLM-Large | WavLM-Large Fairseq checkpoint code | Microsoft WavLM-Large model, pinned Hub revision |
| Audio rate / input size | 16 kHz / 4 s | fixed 64,600 samples | 16 kHz / 64,600 samples (4.0375 s) |
| Frame stride | approximately 50 Hz | 320 samples; labels sampled at frame centers | same |
| Mix ratio | 10–30% best setting | integer splice with 10–30% bounds | uniform ratio in [0.10, 0.30] |
| LoRA targets | Q/K/V and FFN dense layers | all Transformer layers; Q/K/V and FFN | all 24 layers; Q/K/V, intermediate_dense, output_dense |
| LoRA rank | 32 | alpha=64, dropout=0.05, bias=none in a local config | same; alpha/dropout are recovered defaults, not paper-reported |
| Post-training LR | 4e-4 | a generic local config used 1e-4 | paper value: 4e-4 |
| Fine-tuning LR | 5e-5 | a generic local config used separate lower LoRA/head rates | paper value: 5e-5 for the release optimizer |
| Optimizer | not specified | AdamW in local configs | AdamW |
| Post-/fine-tune epochs | not specified | a local two-stage config contains 15/20 | release starting values: 15/20 |
| Weight decay / schedule | not specified | local configs vary by experiment | stage 1: 1e-4; stage 2: 5e-3; 3% linear warmup + cosine decay |
| Compute | 4 NVIDIA H200, global batch 256 | local run scripts/configs differ across experiments | 4 GPUs x 64 per GPU, BF16 |
| Random seed | not specified | no unique paper-run seed recovered | 1234 (command default) |

The YAML is a transparent working recipe, not a recovered record of every setting in the exact run that produced each table. In particular, the paper's stage learning rates take precedence over conflicting values in local generic experiment configs. Exact checkpoint-level reproduction requires the authors' original seed, run-specific schedule, and exact data manifest/version.

## 2. Environment and WavLM weights

The package versions are pinned in requirements.txt; environment.yml gives Conda with Python 3.11, PyTorch 2.5.1, and CUDA 12.4.

~~~bash
conda env create -f environment.yml
conda activate mfpt
python -m pip install -e .
~~~

The first model construction downloads microsoft/wavlm-large at revision c1423ed94bb01d80a3f5ce5bc39f6026a0f4828c. The large checkpoint requires substantial disk cache and network access. For restricted/offline clusters, pre-populate the Hugging Face cache with the same repository revision and set HF_HOME or HF_HUB_CACHE before launching. Do not put downloaded weight files in this repository.

WavLM expects 16-kHz audio. The dataset reader downmixes multi-channel input by channel mean, resamples with polyphase resampling when needed, takes a random contiguous crop for long training examples, and zero-pads short examples at the end. Evaluation crops are fixed from the start of the waveform; short files are still padded at the end. No loudness normalization, mixup augmentation, cross-fade, or external augmentation is added.

## 3. Manifest preparation

Training and development rows need labels. For an evaluation split whose labels are unavailable, retain the label column and leave values empty; scoring will emit per-utterance scores without trying to calculate EER.

Prepare a separate CSV per dataset split with exactly the required fields utterance_id, path, label. Example:

~~~csv
utterance_id,path,label
ASV5_train_0001,/datasets/asv5/audio/utt_0001.wav,bonafide
ASV5_train_0002,/datasets/asv5/audio/utt_0002.wav,spoof
~~~

Accepted labels:

| Meaning | Manifest labels |
| --- | --- |
| bona fide | bonafide, bona_fide, genuine, real, or 1 |
| spoof | spoof, fake, deepfake, or 0 |

Paths can be absolute, relative to the manifest's directory, or relative to an explicit --audio-root. Keep official split membership and speaker/utterance IDs. For every Stage-1 train and development manifest, both classes must be present because each base needs an opposite-class donor. Do not let train and development/evaluation splits share an utterance. Example checks:

~~~bash
python scripts/validate_manifest.py data/asv5_train.csv
python scripts/validate_manifest.py data/asv5_dev.csv
python scripts/validate_manifest.py data/asv19la_train.csv
python scripts/validate_manifest.py data/asv19la_dev.csv
~~~

The utility reports class counts, source sample rates, and duration ranges and verifies that every referenced file can be found. It does not convert official protocol files: protocol layouts vary across ASVspoof releases, so create the CSV from the official protocol while preserving its original split and label mapping.

For low-resource ASVspoof 2019 LA runs, make a deterministic class-stratified subset of the training manifest only. Reuse the full official validation manifest:

~~~bash
python scripts/subsample_manifest.py data/asv19la_train.csv data/asv19la_train_20pct.csv \
  --fraction 0.20 --seed 1234
~~~

The paper reports results at 20%, 40%, 60%, 80%, and 100%. Save the generated manifest with run artifacts so the exact sampled IDs remain auditable.

## 4. Stage 1: ASVspoof 5 Mix-Frame post-training

Use the official ASVspoof 5 train and development splits. The post-training dataset reads one base waveform per row and samples an opposite-class donor independently at every item. Each is fitted to 64,600 samples; a random 10–30% contiguous donor span is pasted into the base. The source-frame target switches to the donor label only when the frame center falls inside that span.

On the paper compute setup (four H200 GPUs), this command has a global batch size of 256:

~~~bash
torchrun --standalone --nnodes=1 --nproc_per_node=4 -m mfpt.train \
  --stage posttrain \
  --config configs/asvspoof5_to_asvspoof19la.yaml \
  --train-manifest data/asv5_train.csv \
  --valid-manifest data/asv5_dev.csv \
  --output-dir outputs/asv5_mfpt \
  --seed 1234
~~~

The run writes:

| Artifact | Meaning |
| --- | --- |
| posttrain_best.pt | Lowest frame-level development BCE; initialize Stage 2 from this |
| posttrain_last.pt | Last epoch; includes model, optimizer, scheduler, epoch, and config |

The development set uses the same stochastic donor/splice operation, so its frame BCE and EER have sampling noise. Use these values for checkpoint tracking, not as fixed deterministic measurements of an unmodified development utterance.

## 5. Stage 2: utterance-level fine-tuning

### ASVspoof 5 Track 1 result

For the paper's ASVspoof 5 single-model result, fine-tune using the official ASVspoof 5 train/development manifests:

~~~bash
torchrun --standalone --nnodes=1 --nproc_per_node=4 -m mfpt.train \
  --stage finetune \
  --config configs/asvspoof5_to_asvspoof19la.yaml \
  --train-manifest data/asv5_train.csv \
  --valid-manifest data/asv5_dev.csv \
  --init-checkpoint outputs/asv5_mfpt/posttrain_best.pt \
  --output-dir outputs/asv5_finetune \
  --seed 1234
~~~

### ASVspoof 2019 LA to ASVspoof 2021 LA/DF

For the transfer setting, first post-train on ASVspoof 5 as above, then fine-tune on ASVspoof 2019 LA:

~~~bash
torchrun --standalone --nnodes=1 --nproc_per_node=4 -m mfpt.train \
  --stage finetune \
  --config configs/asvspoof5_to_asvspoof19la.yaml \
  --train-manifest data/asv19la_train.csv \
  --valid-manifest data/asv19la_dev.csv \
  --init-checkpoint outputs/asv5_mfpt/posttrain_best.pt \
  --output-dir outputs/asv19la_finetune \
  --seed 1234
~~~

The fine-tune checkpoint criterion in this release is minimum development EER; the paper does not specify an exact checkpoint-selection rule. Use finetune_best.pt to produce scores for each held-out evaluation domain:

~~~bash
python -m mfpt.evaluate \
  --checkpoint outputs/asv19la_finetune/finetune_best.pt \
  --manifest data/asv21la_eval.csv \
  --output outputs/asv21la_scores.csv

python -m mfpt.evaluate \
  --checkpoint outputs/asv19la_finetune/finetune_best.pt \
  --manifest data/asv21df_eval.csv \
  --output outputs/asv21df_scores.csv
~~~

Scores are bonafide_logit - spoof_logit; larger means more likely bona fide. The included trainer linearly interpolates between ROC operating points to calculate EER. For official challenge reporting, also run the challenge's prescribed scoring/evaluation tool on the saved per-utterance scores.

## 6. Training controls and reproducibility

- --seed sets Python, NumPy, and PyTorch seeds (rank-offset in DDP). DataLoader workers are seeded from PyTorch's worker seed.
- gradient_accumulation_steps controls optimizer accumulation. Effective batch is per-GPU batch × GPU count × accumulation.
- precision: bf16 uses CUDA BF16 autocast and is chosen for H200; use fp32 on CPU or when needed. These precision details are release defaults, not specified in the paper.
- max_grad_norm clips trainable gradients. Original WavLM parameters remain frozen.
- Stage 1 trains only LoRA plus the final-layer frame discriminator. Stage 2 trains LoRA, Attentive Merging, and ECAPA-TDNN; the frame discriminator is frozen and unused.
- Checkpoint resume: pass --resume outputs/.../posttrain_last.pt or --resume outputs/.../finetune_last.pt for the matching stage and config. Fine-tuning initialization from the selected Stage-1 checkpoint uses --init-checkpoint instead.
- Record the exact YAML, manifest files and hashes, source dataset release, Hugging Face revision, machine/GPU details, command, seed, and commit hash with each experiment. Do not publish private audio or generated weights unless their licenses permit it.
- Each saved checkpoint includes the run seed, source-code revision when available, SHA-256 hashes of the train/validation manifests, world size, batch size, accumulation, precision, and WavLM model revision. Manifest contents and absolute audio paths are not copied into the checkpoint.

## 7. Expected resource profile

The full WavLM-Large weights are roughly 1.2 GB on disk; optimizer-free LoRA adapters are much smaller, but training activations dominate memory. The paper reports 4 H200 GPUs and global batch 256. The supplied profile is intended for that hardware. Lower per-GPU batch size if necessary and adjust accumulation; memory use also depends on Transformers/PyTorch kernels, checkpointing, and worker count. The reference implementation enables Transformer gradient checkpointing by default.

## 8. What remains unspecified by the paper

The paper does not fully specify the random seed, epoch counts, optimizer type/betas, weight decay, learning-rate schedule/warmup, LoRA alpha/dropout, mixed precision, exact Stage-1 development-split evaluation policy, and checkpoint selection rule. It does specify 4 H200 GPUs, global batch 256, 4-s input, stage learning rates, LoRA rank, and the best 10–30% mixing range. The released YAML fills the omitted values using an explicit starter configuration, partly informed by local experiment code, and keeps those assumptions visible.

The paper's method text says 4 s; the recovered source uses 64,600 samples. The release uses 64,600 to retain the concrete source implementation and its 201-frame alignment. The paper's reported values and tables remain the target; this release is honest about the still-needed run metadata rather than claiming exact recovery.
