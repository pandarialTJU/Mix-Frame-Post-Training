"""Evaluate a fine-tuned MFPT checkpoint on a labeled CSV manifest."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch
from contextlib import nullcontext
from torch.utils.data import DataLoader

from mfpt.data import UtteranceDataset, read_manifest
from mfpt.metrics import equal_error_rate
from mfpt.model import MFPTModel


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--audio-root", default=None)
    parser.add_argument("--output", required=True, help="Per-utterance CSV score path")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    model = MFPTModel(**config["model"])
    model.load_state_dict(checkpoint["model_state"])
    model.set_stage("finetune")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()

    records = read_manifest(args.manifest, args.audio_root, require_labels=False)
    loader = DataLoader(
        UtteranceDataset(records, random_crop=False),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    precision = str(config.get("precision", "bf16"))
    use_amp = device.type == "cuda" and precision != "fp32"
    amp_dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    rows: list[tuple[str, int | None, float]] = []
    with torch.inference_mode():
        for waveforms, labels, utterance_ids in loader:
            waveforms = waveforms.to(device, non_blocking=True)
            context = (
                torch.autocast(device_type="cuda", dtype=amp_dtype)
                if use_amp
                else nullcontext()
            )
            with context:
                logits = model(waveforms, stage="finetune")
            scores = (logits[:, 1] - logits[:, 0]).float().cpu().numpy()
            rows.extend(
                (str(utt_id), None if int(label) < 0 else int(label), float(score))
                for utt_id, label, score in zip(utterance_ids, labels.tolist(), scores.tolist())
            )

    labels = [row[1] for row in rows]
    scores = [row[2] for row in rows]
    has_all_labels = all(label is not None for label in labels)
    eer_value = equal_error_rate([int(label) for label in labels], scores) if has_all_labels else None
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("utterance_id", "label", "bonafide_minus_spoof_logit"))
        writer.writerows(
            (utterance_id, "" if label is None else label, score)
            for utterance_id, label, score in rows
        )
    if eer_value is None:
        print("EER not computed because this manifest has unlabeled utterances.")
    else:
        print(f"EER: {eer_value * 100:.3f}%")
    print(f"Scores written to: {output_path}")


if __name__ == "__main__":
    main()
