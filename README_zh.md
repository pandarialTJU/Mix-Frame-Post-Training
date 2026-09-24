# MFPT：Mix-Frame Post-Training

这是论文《Supervised Post-training of Speech Foundation Models for Robust Adaptation in Speech Deepfake Detection》（Interspeech 2026）的训练代码发布仓库。方法使用 **WavLM-Large**，先以异类片段拼接和帧级监督做 post-training，再以 Attentive Merging + ECAPA-TDNN 做句级微调。

论文：[arXiv:2606.25328](https://arxiv.org/abs/2606.25328) · [英文主 README](README.md) · [方法细节](docs/METHOD.md) · [逐步复现指南](docs/REPRODUCTION.md)

论文报告的单模型结果包括 ASVspoof 5 Track 1 EER 4.50%，以及在 ASVspoof 2019 LA 上训练后，ASVspoof 2021 LA / DF EER 分别为 3.88% / 4.04%。这些是论文结果，不代表本仓库已经重新训练并复现。

## 方法概览

1. 输入单声道 16 kHz 波形，裁剪或补零到 64,600 点（约 4.04 秒；论文中简写为 4 秒）。
2. 对每个 base 样本，从相反类别随机抽取 donor，将连续 10%–30% 音频片段替换到 base 中。按 WavLM 320 点帧移对应的帧中心生成硬二分类标签。
3. 第一阶段使用 WavLM-Large 最后一层特征和线性帧判别器，训练 LoRA（rank 32，作用于所有层的 Q/K/V 和 FFN）及判别器，目标为 BCEWithLogits。
4. 第二阶段保留 WavLM LoRA，丢弃帧判别器；融合 24 层输出后送入 ECAPA-TDNN，按句级真/假标签做交叉熵微调。

## 快速开始

先按 ASVspoof 官方数据协议制作 CSV 清单，格式如下：

~~~csv
utterance_id,path,label
sample_001,/data/audio/sample_001.wav,bonafide
sample_002,/data/audio/sample_002.wav,spoof
~~~

模型权重从 Microsoft 的 Hugging Face 仓库下载固定版本；仓库不分发权重、音频或 trial 文件。完整安装方法、ASVspoof 5 → ASVspoof 2019 LA 的两阶段命令、ASVspoof 5 评估命令、低资源 20%–100% 子集方法均见[复现指南](docs/REPRODUCTION.md)。

论文报告使用 4 张 NVIDIA H200、总 batch size 256。配置默认每卡 64 个样本；阶段学习率按论文设置为 post-training 4e-4、fine-tuning 5e-5。

## 重要复现说明

论文没有公开随机种子、优化器细节、训练轮数、权重衰减、学习率调度、LoRA alpha/dropout、混合精度和 checkpoint 选择规则。15/20 轮、AdamW、alpha 64 和 dropout 0.05 可在本地通用配置中找到；3% warmup + cosine、BF16 等则是本仓库给出的运行默认值，不是论文事实。配置将论文明确值、恢复值和发布默认值分开记录，不声称未报告值就是论文原始运行参数。训练时建议保留每份 manifest、配置、数据版本、commit 和 seed。

LICENSE 适用于本仓库代码；WavLM 权重和各数据集的使用条款单独适用，详见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
