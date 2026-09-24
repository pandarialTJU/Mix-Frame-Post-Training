"""Create a deterministic, class-stratified subset of a training manifest."""

from __future__ import annotations

import argparse
import csv
import random

from mfpt.data import read_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest")
    parser.add_argument("output")
    parser.add_argument("--fraction", type=float, required=True)
    parser.add_argument("--audio-root", default=None)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()
    if not 0.0 < args.fraction <= 1.0:
        parser.error("--fraction must be in (0, 1].")

    records = read_manifest(args.manifest, args.audio_root)
    rng = random.Random(args.seed)
    selected_ids: set[str] = set()
    for label in (0, 1):
        members = [row for row in records if row.label == label]
        count = max(1, round(len(members) * args.fraction))
        selected_ids.update(row.utterance_id for row in rng.sample(members, min(count, len(members))))
    with open(args.output, "w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("utterance_id", "path", "label"))
        for row in records:
            if row.utterance_id in selected_ids:
                writer.writerow((row.utterance_id, str(row.path), row.label))
    print(f"Wrote {len(selected_ids)} of {len(records)} utterances to {args.output}")


if __name__ == "__main__":
    main()
