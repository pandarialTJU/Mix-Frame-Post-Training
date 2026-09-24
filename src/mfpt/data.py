"""Dataset and audio preprocessing for the MFPT recipe."""

from __future__ import annotations

import csv
import random
from dataclasses import dataclass
from math import gcd
from pathlib import Path
from typing import Iterable

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from torch.utils.data import Dataset


SAMPLE_RATE = 16_000
NUM_SAMPLES = 64_600  # 4.0375 s; rounded to 4 s in the paper.
WAVLM_STRIDE = 320


@dataclass(frozen=True)
class Utterance:
    utterance_id: str
    path: Path
    label: int | None  # 0=spoof, 1=bonafide, None=unlabeled inference item


def _parse_label(value: str | None, line_number: int, require_label: bool) -> int | None:
    normalized = (value or "").strip().lower()
    if normalized in {"", "unknown", "unlabeled", "-"}:
        if not require_label:
            return None
        raise ValueError(f"Missing label on training/evaluation manifest line {line_number}")
    if normalized in {"1", "bonafide", "bona_fide", "genuine", "real"}:
        return 1
    if normalized in {"0", "spoof", "fake", "deepfake"}:
        return 0
    raise ValueError(
        f"Unknown label {value!r} on manifest line {line_number}; "
        "use 0/spoof or 1/bonafide."
    )


def read_manifest(
    path: str | Path,
    audio_root: str | Path | None = None,
    require_labels: bool = True,
) -> list[Utterance]:
    """Read CSV with columns ``utterance_id,path,label``."""
    manifest = Path(path).expanduser().resolve()
    root = Path(audio_root).expanduser().resolve() if audio_root else manifest.parent
    records: list[Utterance] = []
    seen: set[str] = set()
    with manifest.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"utterance_id", "path", "label"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(
                f"{manifest} must have CSV columns: utterance_id,path,label"
            )
        for line_number, row in enumerate(reader, start=2):
            utt_id = (row.get("utterance_id") or "").strip()
            raw_path = (row.get("path") or "").strip()
            if not utt_id or not raw_path:
                raise ValueError(f"Missing utterance_id or path at {manifest}:{line_number}")
            if utt_id in seen:
                raise ValueError(f"Duplicate utterance_id {utt_id!r} at line {line_number}")
            seen.add(utt_id)
            audio_path = Path(raw_path).expanduser()
            if not audio_path.is_absolute():
                audio_path = root / audio_path
            audio_path = audio_path.resolve()
            if not audio_path.is_file():
                raise FileNotFoundError(f"Audio file not found for {utt_id}: {audio_path}")
            records.append(
                Utterance(
                    utt_id,
                    audio_path,
                    _parse_label(row["label"], line_number, require_labels),
                )
            )
    if not records:
        raise ValueError(f"No utterances found in {manifest}")
    return records


def load_mono_16k(path: Path) -> np.ndarray:
    audio, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    if audio.shape[0] == 0:
        raise ValueError(f"Empty audio file: {path}")
    audio = audio.mean(axis=1, dtype=np.float32)
    if sample_rate != SAMPLE_RATE:
        divisor = gcd(int(sample_rate), SAMPLE_RATE)
        audio = resample_poly(
            audio,
            SAMPLE_RATE // divisor,
            int(sample_rate) // divisor,
        ).astype(np.float32, copy=False)
    if not np.isfinite(audio).all():
        raise ValueError(f"NaN or infinity in audio file: {path}")
    return audio


def fit_length(audio: np.ndarray, random_crop: bool) -> np.ndarray:
    if len(audio) < NUM_SAMPLES:
        return np.pad(audio, (0, NUM_SAMPLES - len(audio)), mode="constant")
    if len(audio) == NUM_SAMPLES:
        return audio
    start = random.randint(0, len(audio) - NUM_SAMPLES) if random_crop else 0
    return audio[start : start + NUM_SAMPLES]


class UtteranceDataset(Dataset):
    """Fixed-length waveforms for the downstream utterance-level stage."""

    def __init__(self, records: Iterable[Utterance], random_crop: bool) -> None:
        self.records = list(records)
        self.random_crop = random_crop

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, str]:
        row = self.records[index]
        audio = fit_length(load_mono_16k(row.path), self.random_crop)
        return (
            torch.from_numpy(np.array(audio, dtype=np.float32, copy=True)),
            torch.tensor(-1 if row.label is None else row.label, dtype=torch.long),
            row.utterance_id,
        )


class MixFrameDataset(Dataset):
    """Opposite-class cut-and-paste samples and center-aligned frame labels."""

    def __init__(
        self,
        records: Iterable[Utterance],
        mix_ratio: tuple[float, float] = (0.10, 0.30),
    ) -> None:
        self.records = list(records)
        self.mix_ratio = mix_ratio
        if any(row.label is None for row in self.records):
            raise ValueError("Mix-frame training requires a label for every utterance")
        self.class_indices = {
            label: [i for i, row in enumerate(self.records) if row.label == label]
            for label in (0, 1)
        }
        for label, indices in self.class_indices.items():
            if not indices:
                name = "spoof" if label == 0 else "bonafide"
                raise ValueError(f"Mix-frame manifest must contain at least one {name} sample")
        if not 0.0 < mix_ratio[0] <= mix_ratio[1] < 1.0:
            raise ValueError(f"Invalid mix ratio range: {mix_ratio}")

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, str]:
        base = self.records[index]
        injector = self.records[random.choice(self.class_indices[1 - base.label])]
        base_audio = fit_length(load_mono_16k(base.path), random_crop=True).copy()
        injector_audio = fit_length(load_mono_16k(injector.path), random_crop=True)

        splice_length = int(round(random.uniform(*self.mix_ratio) * NUM_SAMPLES))
        start = random.randint(0, NUM_SAMPLES - splice_length)
        end = start + splice_length
        mixed = base_audio
        mixed[start:end] = injector_audio[start:end]

        num_frames = NUM_SAMPLES // WAVLM_STRIDE
        centers = np.arange(num_frames, dtype=np.int64) * WAVLM_STRIDE + WAVLM_STRIDE // 2
        centers = np.minimum(centers, NUM_SAMPLES - 1)
        frame_labels = np.full(num_frames, base.label, dtype=np.float32)
        frame_labels[(centers >= start) & (centers < end)] = injector.label
        return (
            torch.from_numpy(mixed),
            torch.from_numpy(frame_labels),
            base.utterance_id,
        )
