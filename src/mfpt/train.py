"""Distributed trainer for the MFPT post-training and fine-tuning stages."""

from __future__ import annotations

import argparse
import hashlib
import math
import os
import random
import subprocess
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import yaml
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler

from mfpt.data import (
    NUM_SAMPLES,
    SAMPLE_RATE,
    WAVLM_STRIDE,
    MixFrameDataset,
    UtteranceDataset,
    read_manifest,
)
from mfpt.metrics import equal_error_rate
from mfpt.model import MFPTModel


def is_distributed() -> bool:
    return int(os.environ.get("WORLD_SIZE", "1")) > 1


def setup_device() -> tuple[bool, int, int, torch.device]:
    distributed = is_distributed()
    if distributed:
        dist.init_process_group(backend="nccl", init_method="env://")
        rank = dist.get_rank()
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        return True, rank, local_rank, torch.device("cuda", local_rank)
    return False, 0, 0, torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_everything(seed: int, rank: int) -> None:
    value = seed + rank
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(value)


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError("Training config must be a YAML mapping")
    return config


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def git_revision() -> str | None:
    repository = Path(__file__).resolve().parents[2]
    try:
        result = subprocess.run(
            ["git", "-C", str(repository), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return result.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def make_loader(
    dataset,
    batch_size: int,
    workers: int,
    distributed: bool,
    train: bool,
) -> tuple[DataLoader, DistributedSampler | None]:
    sampler = DistributedSampler(dataset, shuffle=train) if distributed else None
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=train and sampler is None,
        sampler=sampler,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=train,
        worker_init_fn=seed_worker,
        persistent_workers=workers > 0,
    )
    return loader, sampler


def autocast_context(device: torch.device, precision: str):
    if device.type != "cuda" or precision == "fp32":
        return nullcontext()
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    return torch.autocast(device_type="cuda", dtype=dtype)


def batch_loss(stage: str, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    if stage == "posttrain":
        if logits.shape != labels.shape:
            raise ValueError(
                f"Frame logit/label mismatch: {tuple(logits.shape)} vs {tuple(labels.shape)}. "
                "Check WavLM stride and the fixed waveform length."
            )
        return torch.nn.functional.binary_cross_entropy_with_logits(logits.float(), labels.float())
    return torch.nn.functional.cross_entropy(logits.float(), labels.long())


def evaluate(
    model: MFPTModel,
    loader: DataLoader,
    stage: str,
    device: torch.device,
    precision: str,
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_items = 0
    all_labels: list[int] = []
    all_scores: list[float] = []
    with torch.no_grad():
        for waveforms, labels, _ in loader:
            waveforms = waveforms.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            with autocast_context(device, precision):
                logits = model(waveforms, stage=stage)
                loss = batch_loss(stage, logits, labels)
            if stage == "posttrain":
                total_loss += float(loss.item()) * labels.numel()
                total_items += labels.numel()
                scores = logits.float().sigmoid().flatten().cpu().tolist()
                targets = labels.flatten().cpu().tolist()
            else:
                total_loss += float(loss.item()) * labels.numel()
                total_items += labels.numel()
                scores = (logits[:, 1] - logits[:, 0]).float().cpu().tolist()
                targets = labels.cpu().tolist()
            all_scores.extend(float(score) for score in scores)
            all_labels.extend(int(label) for label in targets)
    return total_loss / max(total_items, 1), equal_error_rate(all_labels, all_scores)


def save_checkpoint(
    path: Path,
    model: MFPTModel,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    stage: str,
    epoch: int,
    metric: float,
    best_metric: float,
    run_metadata: dict[str, Any],
    config: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(
        {
            "stage": stage,
            "epoch": epoch,
            "metric": metric,
            "best_metric": best_metric,
            "run_metadata": run_metadata,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "config": config,
        },
        temporary,
    )
    temporary.replace(path)


def train(args: argparse.Namespace) -> None:
    distributed, rank, local_rank, device = setup_device()
    seed_everything(args.seed, rank)
    config = load_yaml(args.config)
    expected_data_contract = {
        "sample_rate": SAMPLE_RATE,
        "num_samples": NUM_SAMPLES,
        "frame_stride_samples": WAVLM_STRIDE,
    }
    for key, expected in expected_data_contract.items():
        if int(config.get(key, expected)) != expected:
            raise ValueError(
                f"Config {key}={config[key]} conflicts with the fixed MFPT data "
                f"contract ({expected}); update the implementation as well."
            )
    model_cfg = config["model"]
    stage_cfg = config["stages"][args.stage]
    audio_root = args.audio_root

    train_records = read_manifest(args.train_manifest, audio_root)
    valid_records = read_manifest(args.valid_manifest, audio_root)
    train_ids = {row.utterance_id for row in train_records}
    valid_ids = {row.utterance_id for row in valid_records}
    overlap = train_ids & valid_ids
    if overlap:
        preview = ", ".join(sorted(overlap)[:5])
        raise ValueError(f"Train/validation manifests overlap on {len(overlap)} IDs (e.g. {preview})")
    if args.stage == "finetune":
        if {row.label for row in train_records} != {0, 1}:
            raise ValueError("Fine-tuning training manifest must contain spoof and bona-fide labels.")
        if {row.label for row in valid_records} != {0, 1}:
            raise ValueError("Fine-tuning validation manifest must contain both labels for EER.")
    if args.stage == "posttrain":
        train_dataset = MixFrameDataset(train_records, tuple(config["mix_ratio"]))
        valid_dataset = MixFrameDataset(valid_records, tuple(config["mix_ratio"]))
    else:
        train_dataset = UtteranceDataset(train_records, random_crop=True)
        valid_dataset = UtteranceDataset(valid_records, random_crop=False)

    batch_size = int(stage_cfg["batch_size_per_gpu"])
    workers = int(config.get("num_workers", 8))
    if batch_size < 1 or workers < 0:
        raise ValueError("batch_size_per_gpu must be positive and num_workers cannot be negative.")
    if int(stage_cfg["epochs"]) < 1:
        raise ValueError("Each stage must run for at least one epoch.")
    train_loader, sampler = make_loader(train_dataset, batch_size, workers, distributed, True)
    valid_loader, _ = make_loader(valid_dataset, batch_size, workers, False, False)
    if len(train_loader) == 0:
        raise ValueError("Training loader is empty; reduce batch_size_per_gpu or add samples.")

    model = MFPTModel(**model_cfg)
    if args.init_checkpoint:
        checkpoint = torch.load(args.init_checkpoint, map_location="cpu", weights_only=False)
        missing, unexpected = model.load_state_dict(checkpoint["model_state"], strict=False)
        if rank == 0:
            print(
                f"Loaded {args.init_checkpoint}; missing={len(missing)}, "
                f"unexpected={len(unexpected)}"
            )
    model.set_stage(args.stage)
    model.to(device)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not trainable:
        raise RuntimeError("No trainable parameters; LoRA modules were not attached correctly.")

    if distributed:
        model = DistributedDataParallel(
            model,
            device_ids=[local_rank],
            output_device=local_rank,
            find_unused_parameters=False,
        )
    core_model = model.module if distributed else model
    optimizer = torch.optim.AdamW(
        trainable,
        lr=float(stage_cfg["learning_rate"]),
        betas=tuple(stage_cfg.get("betas", [0.9, 0.999])),
        weight_decay=float(stage_cfg.get("weight_decay", 0.0001)),
    )
    accumulation = int(config.get("gradient_accumulation_steps", 1))
    if accumulation < 1:
        raise ValueError("gradient_accumulation_steps must be a positive integer.")
    steps_per_epoch = math.ceil(len(train_loader) / accumulation)
    total_steps = steps_per_epoch * int(stage_cfg["epochs"])
    warmup_steps = int(total_steps * float(stage_cfg.get("warmup_ratio", 0.03)))

    def lr_multiplier(step: int) -> float:
        if warmup_steps and step < warmup_steps:
            return max((step + 1) / warmup_steps, 1e-8)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_multiplier)
    if args.resume:
        resume = torch.load(args.resume, map_location="cpu", weights_only=False)
        core_model.load_state_dict(resume["model_state"])
        optimizer.load_state_dict(resume["optimizer_state"])
        scheduler.load_state_dict(resume["scheduler_state"])
        start_epoch = int(resume["epoch"])
        best_metric = float(resume.get("best_metric", resume["metric"]))
    else:
        start_epoch = 0
        best_metric = float("inf")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    best_path = output_dir / f"{args.stage}_best.pt"
    last_path = output_dir / f"{args.stage}_last.pt"
    precision = str(config.get("precision", "bf16"))
    if precision not in {"bf16", "fp32"}:
        raise ValueError("precision must be either 'bf16' or 'fp32'.")
    if precision == "bf16" and device.type == "cuda" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 precision was selected, but this CUDA device does not support BF16.")
    run_metadata = {
        "seed": args.seed,
        "stage": args.stage,
        "code_revision": git_revision(),
        "train_manifest_sha256": sha256_file(args.train_manifest),
        "valid_manifest_sha256": sha256_file(args.valid_manifest),
        "world_size": dist.get_world_size() if distributed else 1,
        "batch_size_per_gpu": batch_size,
        "gradient_accumulation_steps": accumulation,
        "precision": precision,
        "model_id": model_cfg["model_name_or_path"],
        "model_revision": model_cfg.get("revision"),
    }
    if rank == 0:
        print(
            f"stage={args.stage} device={device} world_size="
            f"{dist.get_world_size() if distributed else 1} "
            f"effective_batch={batch_size * (dist.get_world_size() if distributed else 1) * accumulation} "
            f"trainable_parameters={core_model.trainable_parameter_count():,}"
        )

    for epoch in range(start_epoch, int(stage_cfg["epochs"])):
        if sampler is not None:
            sampler.set_epoch(epoch)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        seen = 0
        for batch_index, (waveforms, labels, _) in enumerate(train_loader):
            waveforms = waveforms.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            with autocast_context(device, precision):
                logits = model(waveforms, stage=args.stage)
                loss = batch_loss(args.stage, logits, labels)
            group_start = (batch_index // accumulation) * accumulation
            group_size = min(accumulation, len(train_loader) - group_start)
            (loss / group_size).backward()
            update_now = (batch_index + 1) % accumulation == 0 or batch_index + 1 == len(train_loader)
            if update_now:
                torch.nn.utils.clip_grad_norm_(trainable, float(config.get("max_grad_norm", 1.0)))
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            running_loss += float(loss.detach().item())
            seen += 1

        if distributed:
            dist.barrier()
        if rank == 0:
            validation_loss, validation_eer = evaluate(
                core_model, valid_loader, args.stage, device, precision
            )
            criterion = validation_loss if args.stage == "posttrain" else validation_eer
            improved = criterion < best_metric
            if improved:
                best_metric = criterion
            save_checkpoint(
                last_path, core_model, optimizer, scheduler, args.stage, epoch + 1,
                criterion, best_metric, run_metadata, config,
            )
            if improved:
                save_checkpoint(
                    best_path, core_model, optimizer, scheduler, args.stage, epoch + 1,
                    criterion, best_metric, run_metadata, config,
                )
            print(
                f"epoch={epoch + 1}/{stage_cfg['epochs']} "
                f"train_loss={running_loss / max(seen, 1):.6f} "
                f"valid_loss={validation_loss:.6f} valid_eer={validation_eer * 100:.3f}% "
                f"lr={optimizer.param_groups[0]['lr']:.3e} best={best_metric:.6f}"
            )
        if distributed:
            dist.barrier()

    if distributed:
        dist.destroy_process_group()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("posttrain", "finetune"), required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--train-manifest", required=True)
    parser.add_argument("--valid-manifest", required=True)
    parser.add_argument("--audio-root", default=None)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--init-checkpoint", default=None, help="Stage-1 checkpoint for fine-tuning")
    parser.add_argument("--resume", default=None, help="Full checkpoint to resume at the next epoch")
    parser.add_argument("--seed", type=int, default=1234)
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
