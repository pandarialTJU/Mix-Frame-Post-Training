# MFPT 复现指南（中文）

主复现文档是英文版 [REPRODUCTION.md](REPRODUCTION.md)，包含所有配置、参数表和命令。本文件提供中文操作说明。

## 配方要点

| 项目 | 设置 |
| --- | --- |
| SSL | Microsoft WavLM-Large，24 层，1024 维；Hugging Face revision 固定在 YAML |
| 音频 | 单声道 16 kHz，裁剪或末尾补零到 64,600 点（4.0375 秒） |
| Mix-Frame | donor 来自相反类别；随机替换 10%–30% 连续波形；按每 320 点的帧中心给硬标签 |
| Stage 1 | 所有层的 Q/K/V 与 FFN 上使用 LoRA rank 32；训练 LoRA 和末层线性帧分类器；BCEWithLogits |
| Stage 2 | 从 Stage 1 最佳 checkpoint 初始化；保留 LoRA，训练 24 层 Attentive Merging 和 ECAPA-TDNN；句级交叉熵 |
| 论文计算设置 | 4 张 NVIDIA H200，总 batch 256；post-training LR 4e-4，fine-tuning LR 5e-5 |

论文没有给出随机种子、epoch 数、优化器参数、学习率调度、weight decay、LoRA alpha/dropout、混合精度和 checkpoint 策略。配置中的 15/20 epochs、AdamW、alpha 64、dropout 0.05、3% warmup + cosine 等属于公开配方默认值/本地配置恢复值，不应声称是论文原始运行参数。详细来源对照见英文指南的配置来源表。

## 数据清单

每个官方数据 split 单独制作一个 CSV，列名固定为 utterance_id、path、label。label 使用 bonafide/1 和 spoof/0。Stage 1 的训练和验证清单都必须含有真假两类，以便从相反类别抽取 donor。音频路径可以绝对路径，也可以相对清单目录。

~~~csv
utterance_id,path,label
ASV5_train_0001,/data/ASVspoof5/audio/a.wav,bonafide
ASV5_train_0002,/data/ASVspoof5/audio/b.wav,spoof
~~~

运行前检查文件和类分布：

~~~bash
python scripts/validate_manifest.py data/asv5_train.csv
python scripts/validate_manifest.py data/asv5_dev.csv
~~~

脚本会统一声道、重采样至 16 kHz、对长音频裁剪、短音频末尾补零。清单必须严格按官方 train/dev/eval 分区生成；不要把 eval 数据用于训练或模型选择。仓库不包含 ASVspoof 音频、protocol 或模型权重。

## 训练顺序

安装环境：

~~~bash
conda env create -f environment.yml
conda activate mfpt
python -m pip install -e .
~~~

ASVspoof 5 主结果：Stage 1 用 ASVspoof 5 train/dev 做帧级 post-training；Stage 2 仍用 ASVspoof 5 train/dev 做句级微调，最后只在官方 Track 1 eval 上打分。

~~~bash
torchrun --standalone --nnodes=1 --nproc_per_node=4 -m mfpt.train \
  --stage posttrain --config configs/asvspoof5_to_asvspoof19la.yaml \
  --train-manifest data/asv5_train.csv --valid-manifest data/asv5_dev.csv \
  --output-dir outputs/asv5_mfpt

torchrun --standalone --nnodes=1 --nproc_per_node=4 -m mfpt.train \
  --stage finetune --config configs/asvspoof5_to_asvspoof19la.yaml \
  --train-manifest data/asv5_train.csv --valid-manifest data/asv5_dev.csv \
  --init-checkpoint outputs/asv5_mfpt/posttrain_best.pt \
  --output-dir outputs/asv5_finetune

python -m mfpt.evaluate \
  --checkpoint outputs/asv5_finetune/finetune_best.pt \
  --manifest data/asv5_eval.csv --output outputs/asv5_scores.csv
~~~

ASVspoof 2021 跨域设置：Stage 1 仍先用 ASVspoof 5 train/dev；Stage 2 改用 ASVspoof 2019 LA train/dev；然后分别在 ASVspoof 2021 LA 和 DF eval 上打分。低资源实验只对 ASVspoof 2019 LA train 清单按类别分层抽取 20%/40%/60%/80%，dev 保持完整：

~~~bash
python scripts/subsample_manifest.py data/asv19la_train.csv \
  data/asv19la_train_20pct.csv --fraction 0.20 --seed 1234
~~~

四卡命令假设每卡 batch=64。显存不足时降低 YAML 中每卡 batch，并增加 gradient accumulation；记录实际有效 batch、卡型、种子和数据清单。ASVspoof 官方评测协议应使用官方评分工具；本仓库输出的分数是 bona-fide logit 减 spoof logit。

## 预期结果与边界

论文目标结果：ASVspoof 5 Track 1 EER 4.50%；ASVspoof 2019 LA 训练后的 ASVspoof 2021 LA/DF EER 分别 3.88% 和 4.04%。仓库没有随代码附带训练权重，也尚未代替使用者在官方数据上重跑，因此这些数值仅是论文目标，不是本地验证结果。

训练权重保存在 outputs/（已由 gitignore 排除）。Stage 1 输出 posttrain_best.pt，按验证帧 BCE 选取；Stage 2 输出 finetune_best.pt，按验证 EER 选取。这是公开实现的 checkpoint 策略，论文未明确该选择规则。
