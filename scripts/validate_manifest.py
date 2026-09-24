"""Check manifest structure, audio decoding, sample rates, and class balance."""

from __future__ import annotations

import argparse
from collections import Counter

import soundfile as sf

from mfpt.data import SAMPLE_RATE, read_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest")
    parser.add_argument("--audio-root", default=None)
    parser.add_argument("--require-16khz", action="store_true")
    args = parser.parse_args()
    rows = read_manifest(args.manifest, args.audio_root)
    counts = Counter(row.label for row in rows)
    durations = []
    sample_rates = Counter()
    for row in rows:
        info = sf.info(row.path)
        sample_rates[info.samplerate] += 1
        durations.append(info.duration)
        if args.require_16khz and info.samplerate != SAMPLE_RATE:
            raise ValueError(f"Expected 16 kHz, got {info.samplerate}: {row.path}")
    if len(counts) < 2:
        raise ValueError("Manifest contains only one class")
    print(f"utterances={len(rows)} spoof={counts[0]} bonafide={counts[1]}")
    print(f"sample_rates={dict(sorted(sample_rates.items()))}")
    print(f"duration_seconds_min={min(durations):.3f} max={max(durations):.3f}")


if __name__ == "__main__":
    main()
