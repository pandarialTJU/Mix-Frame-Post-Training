"""WavLM-Large MFPT model.

The SSL backbone is Microsoft's public WavLM-Large checkpoint. Only LoRA
parameters are trainable inside WavLM; the feature encoder and original
Transformer weights remain frozen. The utterance-level head follows the
Attentive Merging + ECAPA-TDNN implementation used by the authors' code.
"""

from __future__ import annotations

from typing import Literal

import torch
from torch import Tensor, nn
from transformers import WavLMModel
from peft import LoraConfig, TaskType, get_peft_model


class AttentiveMerging(nn.Module):
    """Layer-wise attentive merge: [B, L, T, D] -> [B, T, D]."""

    def __init__(self, num_layers: int = 24, dim: int = 1024) -> None:
        super().__init__()
        self.num_layers = num_layers
        self.dim = dim
        self.layer_projection = nn.Parameter(torch.randn(dim, 1))
        self.layer_mlp_in = nn.Parameter(torch.randn(num_layers, num_layers // 2))
        self.layer_mlp_out = nn.Parameter(torch.randn(num_layers // 2, num_layers))
        merged_dim = num_layers * dim
        hidden_dim = merged_dim // 4
        self.projection = nn.Sequential(
            nn.Linear(merged_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, dim),
        )
        self.activation = nn.SiLU()

    def forward(self, hidden: Tensor) -> Tensor:
        if hidden.ndim != 4:
            raise ValueError(f"Expected [batch,layers,time,dim], got {tuple(hidden.shape)}")
        batch, layers, frames, dim = hidden.shape
        if layers != self.num_layers or dim != self.dim:
            raise ValueError(
                f"AttentiveMerging was built for L={self.num_layers}, D={self.dim}; "
                f"received L={layers}, D={dim}."
            )

        layer_summary = hidden.mean(dim=2, keepdim=True)
        layer_scores = self.activation(torch.matmul(layer_summary, self.layer_projection))
        layer_scores = self.activation(layer_scores.reshape(batch, layers) @ self.layer_mlp_in)
        layer_weights = torch.sigmoid(layer_scores @ self.layer_mlp_out)
        gated = hidden * layer_weights[:, :, None, None]

        # Preserve the authors' feature-major, layer-minor concatenation order.
        merged = gated.permute(0, 2, 3, 1).contiguous().reshape(batch, frames, dim * layers)
        return self.projection(merged)


class SqueezeExcitation(nn.Module):
    def __init__(self, channels: int, bottleneck: int = 128) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Conv1d(channels, bottleneck, kernel_size=1),
            nn.ReLU(),
            nn.Conv1d(bottleneck, channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: Tensor) -> Tensor:
        return x * self.layers(x)


class Res2Bottle2neck(nn.Module):
    """Res2Net-style temporal block used in the authors' ECAPA head."""

    def __init__(
        self,
        in_channels: int,
        channels: int,
        kernel_size: int,
        dilation: int,
        scale: int = 8,
    ) -> None:
        super().__init__()
        width = channels // scale
        self.width = width
        self.num_groups = scale - 1
        self.reduce = nn.Conv1d(in_channels, width * scale, kernel_size=1)
        self.reduce_norm = nn.BatchNorm1d(width * scale)
        padding = (kernel_size // 2) * dilation
        self.convolutions = nn.ModuleList(
            nn.Conv1d(width, width, kernel_size, dilation=dilation, padding=padding)
            for _ in range(self.num_groups)
        )
        self.convolution_norms = nn.ModuleList(
            nn.BatchNorm1d(width) for _ in range(self.num_groups)
        )
        self.expand = nn.Conv1d(width * scale, channels, kernel_size=1)
        self.expand_norm = nn.BatchNorm1d(channels)
        self.activation = nn.ReLU()
        self.se = SqueezeExcitation(channels)

    def forward(self, x: Tensor) -> Tensor:
        residual = x
        pieces = self.reduce_norm(self.activation(self.reduce(x))).split(self.width, dim=1)
        outputs: list[Tensor] = []
        running = None
        for i, (conv, norm) in enumerate(zip(self.convolutions, self.convolution_norms)):
            running = pieces[i] if i == 0 else running + pieces[i]
            running = norm(self.activation(conv(running)))
            outputs.append(running)
        outputs.append(pieces[self.num_groups])
        x = self.expand_norm(self.activation(self.expand(torch.cat(outputs, dim=1))))
        return self.activation(self.se(x) + residual)


class ECAPATDNNHead(nn.Module):
    """ECAPA-TDNN with attentive statistics pooling and a 2-class output."""

    def __init__(self, input_dim: int = 1024, channels: int = 512) -> None:
        super().__init__()
        self.input_projection = nn.Linear(input_dim, channels)
        self.input_activation = nn.ReLU()
        self.input_norm = nn.BatchNorm1d(channels)
        self.block1 = Res2Bottle2neck(channels, channels, 3, dilation=2)
        self.block2 = Res2Bottle2neck(channels, channels, 3, dilation=3)
        self.block3 = Res2Bottle2neck(channels, channels, 3, dilation=4)
        self.mfa = nn.Conv1d(3 * channels, 1536, kernel_size=1)
        self.mfa_activation = nn.ReLU()
        self.attention = nn.Sequential(
            nn.Conv1d(4608, 256, kernel_size=1),
            nn.ReLU(),
            nn.BatchNorm1d(256),
            nn.Tanh(),
            nn.Conv1d(256, 1536, kernel_size=1),
        )
        self.stats_norm = nn.BatchNorm1d(3072)
        self.embedding = nn.Linear(3072, 192)
        self.embedding_norm = nn.BatchNorm1d(192)
        self.classifier = nn.Linear(192, 2)

    def forward(self, frames: Tensor) -> Tensor:
        x = self.input_projection(frames).transpose(1, 2)
        x = self.input_norm(self.input_activation(x))
        x1 = self.block1(x)
        x2 = self.block2(x + x1)
        x3 = self.block3(x + x1 + x2)
        x = self.mfa_activation(self.mfa(torch.cat((x1, x2, x3), dim=1)))

        time = x.size(-1)
        global_stats = torch.cat(
            (
                x,
                x.mean(dim=2, keepdim=True).expand(-1, -1, time),
                x.var(dim=2, keepdim=True).clamp_min(1e-4).sqrt().expand(-1, -1, time),
            ),
            dim=1,
        )
        weights = torch.softmax(self.attention(global_stats), dim=2)
        mean = torch.sum(x * weights, dim=2)
        std = torch.sum(x.square() * weights, dim=2).sub(mean.square()).clamp_min(1e-4).sqrt()
        pooled = torch.cat((mean, std), dim=1)
        pooled = self.stats_norm(pooled)
        pooled = self.embedding_norm(self.embedding(pooled))
        return self.classifier(pooled)


class MFPTModel(nn.Module):
    """WavLM-Large with the MFPT frame head and utterance-level task head."""

    def __init__(
        self,
        model_name_or_path: str = "microsoft/wavlm-large",
        revision: str | None = None,
        lora_rank: int = 32,
        lora_alpha: int = 64,
        lora_dropout: float = 0.05,
        num_layers: int = 24,
        hidden_dim: int = 1024,
        gradient_checkpointing: bool = True,
    ) -> None:
        super().__init__()
        load_kwargs = {"revision": revision} if revision else {}
        wavlm = WavLMModel.from_pretrained(model_name_or_path, **load_kwargs)
        if wavlm.config.num_hidden_layers != num_layers or wavlm.config.hidden_size != hidden_dim:
            raise ValueError(
                "The requested backbone is not WavLM-Large: expected 24 layers x 1024 dims, "
                f"got {wavlm.config.num_hidden_layers} x {wavlm.config.hidden_size}."
            )

        # Hugging Face names its two Transformer FFN projections
        # intermediate_dense/output_dense (the original Fairseq code calls
        # these fc1/fc2). The original WavLM weights stay frozen.
        lora = LoraConfig(
            task_type=TaskType.FEATURE_EXTRACTION,
            r=lora_rank,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            bias="none",
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "intermediate_dense",
                "output_dense",
            ],
        )
        self.wavlm = get_peft_model(wavlm, lora)
        if gradient_checkpointing:
            self.wavlm.gradient_checkpointing_enable()

        self.num_layers = num_layers
        self.hidden_dim = hidden_dim
        self.frame_classifier = nn.Linear(hidden_dim, 1)
        nn.init.xavier_uniform_(self.frame_classifier.weight)
        nn.init.zeros_(self.frame_classifier.bias)
        self.attentive_merging = AttentiveMerging(num_layers, hidden_dim)
        self.utterance_classifier = ECAPATDNNHead(hidden_dim)

    def set_stage(self, stage: Literal["posttrain", "finetune"]) -> None:
        """Freeze all original WavLM parameters; enable only stage-specific heads."""
        for parameter in self.parameters():
            parameter.requires_grad_(False)
        for name, parameter in self.wavlm.named_parameters():
            if "lora_" in name:
                parameter.requires_grad_(True)

        if stage == "posttrain":
            for parameter in self.frame_classifier.parameters():
                parameter.requires_grad_(True)
        elif stage == "finetune":
            for module in (self.attentive_merging, self.utterance_classifier):
                for parameter in module.parameters():
                    parameter.requires_grad_(True)
        else:
            raise ValueError(f"Unknown training stage: {stage}")

    def forward(self, waveforms: Tensor, stage: Literal["posttrain", "finetune"]) -> Tensor:
        outputs = self.wavlm(
            input_values=waveforms,
            output_hidden_states=(stage == "finetune"),
            return_dict=True,
        )
        if stage == "posttrain":
            # The paper attaches q_psi to the final Transformer representation.
            return self.frame_classifier(outputs.last_hidden_state).squeeze(-1)
        if stage == "finetune":
            # Transformers 4.48.3 records both the input and output at each
            # encoder block. Select the post-block state at odd tuple indices,
            # yielding exactly one contextual representation per WavLM layer.
            hidden_states = outputs.hidden_states
            if hidden_states is None:
                raise RuntimeError("WavLM returned no hidden states for fine-tuning.")
            if len(hidden_states) in {2 * self.num_layers, 2 * self.num_layers + 1}:
                all_states = list(hidden_states[1::2][: self.num_layers])
                if len(hidden_states) == 2 * self.num_layers + 1:
                    # Stable-layer-norm variants append one final normalized output.
                    all_states[-1] = hidden_states[-1]
            elif len(hidden_states) == self.num_layers + 1:
                all_states = hidden_states[1:]
            elif len(hidden_states) == self.num_layers:
                all_states = hidden_states
            else:
                raise RuntimeError(
                    f"Expected hidden states for {self.num_layers} Transformer layers; "
                    f"received {len(hidden_states)} tensors."
                )
            if len(all_states) != self.num_layers:
                raise RuntimeError(
                    f"Could not select {self.num_layers} post-layer representations "
                    f"from {len(hidden_states)} WavLM hidden-state tensors."
                )
            hidden = torch.stack(all_states, dim=1)  # [B, 24, T, 1024]
            merged = self.attentive_merging(hidden)
            return self.utterance_classifier(merged)
        raise ValueError(f"Unknown training stage: {stage}")

    def trainable_parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
