# MFPT method and model specification

This document describes the method in the MFPT paper and maps it to the reference implementation in this repository. MFPT is **supervised post-training**: the source utterances provide bona-fide/spoof labels, and the splice pattern supplies frame targets. It is not an unsupervised WavLM objective and does not train a waveform generator.

## 1. Notation and task

For a mono waveform sampled at 16 kHz, let \(x\in\mathbb R^T\) and \(y\in\{0,1\}\), where 0 is spoof and 1 is bona fide. WavLM-Large produces 50-Hz contextual frame representations \(h_{1:N}=f_\theta(x)\), with a 320-sample frame stride. The downstream detector produces two utterance logits for the same classes.

The paper describes a fixed duration of 4 s. The released training code uses the source experiment's concrete length **64,600 samples** (4.0375 s at 16 kHz); for this length, WavLM produces 201 Transformer frames. This explicit sample count is retained so that input and frame-label shapes are deterministic.

## 2. Stage 1 — Mix-Frame perturbation and frame-level post-training

For each base utterance \((x_b,y_b)\), independently sample a donor \((x_i,y_i)\) from the opposite class, \(y_i=1-y_b\). Crop long waveforms and zero-pad short waveforms to 64,600 samples. Draw \(r\sim U[0.10,0.30]\), set splice duration \(\ell=\mathrm{round}(rT)\), and choose a start \(\alpha\) uniformly from legal integer sample positions. Replace one contiguous waveform segment:

\[
\widetilde{x}[t] = \begin{cases}x_i[t],&\alpha\leq t<\alpha+\ell,\\ x_b[t],&\text{otherwise.}\end{cases}
\]

This is cut-and-paste, not linear-amplitude MixUp. The donor uses its own crop at the same crop-relative sample interval; the splice is not speech- or speaker-aligned and has no cross-fade.

WavLM's frame stride is \(s=320\). For frame index \(n=0,\ldots,200\), use center sample \(c_n=ns+s/2\). The frame target is the class of the source occupying that center:

\[
y_n^{\mathrm{frm}}=\begin{cases}y_i,&\alpha\leq c_n<\alpha+\ell,\\y_b,&\text{otherwise.}\end{cases}
\]

The target is hard binary. Frames whose receptive fields overlap a splice edge are not masked or assigned a soft target. The code checks that WavLM's output sequence length equals the generated target length; an unexpected backbone/length combination fails with a shape error rather than silently resizing labels.

### Frame discriminator and loss

The discriminator is one linear projection from the final WavLM Transformer layer (dimension 1024) to one logit per frame:

\[
z_n=\mathbf w^\top h_n^{(24)}+b,\qquad
\mathcal L_{\mathrm{PT}}=\operatorname{BCEWithLogits}(z,y^{\mathrm{frm}}).
\]

Binary cross-entropy with logits receives raw logits (no sigmoid before the loss). Positive probability means bona fide. Only LoRA and this frame head are updated. WavLM's original convolutional feature extractor and all original Transformer parameters are frozen.

**Implementation correspondence.** The paper specifies the discriminator on the final Transformer frame representation \(h_n^{(L)}\). This release follows that definition. A historical local model variant also applied Attentive Merging before its frame classifier; that is a different code path, so reproducing that particular checkpoint/trainer is not identical to this paper-aligned implementation.

### LoRA placement

LoRA is attached to all 24 WavLM Transformer layers at the self-attention query, key, and value projections and both feed-forward dense projections. The paper specifies rank \(r=32\); the local WavLM configuration recovers alpha=64, dropout=0.05, and no bias adaptation. The source checkpoint weights stay frozen; low-rank updates are optimized. The Hugging Face WavLM implementation names the FFN projections intermediate_dense and output_dense (the upstream Fairseq implementation uses fc1 and fc2).

## 3. Stage 2 — Utterance-level fine-tuning

Initialize from the selected Stage-1 checkpoint. Discard the frame discriminator for prediction and retain the WavLM LoRA adapters. Request hidden states, select the post-block representation from each of the 24 Transformer layers, and stack them as \(H\in\mathbb R^{B\times24\times N\times1024}\). With the pinned Transformers 4.48.3 WavLM implementation, the internal hidden-state tuple records both pre-block and post-block values; the release explicitly selects one post-block tensor per layer rather than taking the tuple's last 24 entries.

### Attentive Merging

The reference implementation follows the authors' AttM module. It averages each layer over time and projects the 1024-dimensional summary to one scalar per layer. A two-layer layer-axis MLP produces 24 sigmoid gates. Each gate multiplies all frames and channels of the corresponding layer. The gated maps are concatenated along the feature dimension and projected back to 1024 dimensions:

    [B,24,T,1024]
      -> temporal mean per layer
      -> shared 1024-to-1 projection + SiLU
      -> layer MLP 24 -> 12 -> 24 + sigmoid
      -> gate each layer map
      -> concatenate to [B,T,24*1024]
      -> Linear(24576,6144) + SiLU + Linear(6144,1024)
      -> [B,T,1024]

The layer gates use sigmoid, not a softmax over layers. Concatenation follows feature-major, layer-minor order. The released code implements the effective forward computation of the local AttM source, while not registering an unused Linear(6144,6144) object that had accidentally been passed as the inplace flag to SiLU; this does not change the module's forward function.

### ECAPA-TDNN backend

The classifier maps merged frame features through a 512-channel projection, three residual Res2Bottle2neck blocks (kernel size 3, dilations 2/3/4, scale 8), and a 1536-channel multi-layer feature aggregation projection. Attentive statistics pooling predicts a temporal softmax for 1536 channels and concatenates weighted mean and standard deviation (3072 dimensions). Batch normalization, a 192-dimensional embedding, and a 2-logit linear classifier produce utterance scores. The implementation is in [src/mfpt/model.py](../src/mfpt/model.py).

### Fine-tuning loss and trainable parameters

Train with utterance-level cross-entropy on original bona-fide/spoof labels. Update the LoRA adapters, Attentive Merging, and ECAPA-TDNN. Freeze original WavLM parameters; do not include the Stage-1 frame loss in Stage 2. No external waveform augmentation is used in the paper's reported recipe.

## 4. Stage sequence and data domains

The cross-domain and low-resource setting explicitly reported in the paper is:

    ASVspoof 5 train/dev --(Stage 1, Mix-Frame BCE)--> post-trained WavLM
    ASVspoof 2019 LA train/dev --(Stage 2, utterance CE)--> final detector
    ASVspoof 2019 LA eval + ASVspoof 2021 LA/DF eval --> EER

For the ASVspoof 5 main result, use the official ASVspoof 5 train/dev splits for Stage 1 and Stage 2 and evaluate once on the official Track 1 evaluation set. The low-resource results use 20%, 40%, 60%, 80%, or 100% of the ASVspoof 2019 LA training partition for Stage 2, while retaining the full official development partition for checkpoint selection. See [REPRODUCTION.md](REPRODUCTION.md) for commands and manifest handling.

## 5. Paper-reported benchmark results

| Setting | Evaluation | EER |
| --- | --- | ---: |
| MFPT, ASVspoof 5 Track 1 | official eval | 4.50% |
| MFPT, train on ASVspoof 2019 LA | ASVspoof 2021 LA | 3.88% |
| MFPT, train on ASVspoof 2019 LA | ASVspoof 2021 DF | 4.04% |
| MFPT, train on ASVspoof 2019 LA | mean of 2021 LA/DF | 3.96% |

Source: Pan, Sailor, and Wu, [arXiv:2606.25328](https://arxiv.org/abs/2606.25328), Tables 1–4. Numbers depend on official data, protocol, and evaluation implementations; they are reference targets, not guarantees.
