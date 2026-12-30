"""Rebuild one Cholec80 head from single-encoder NPZ files and released QA labels."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from surgiverse.experiments.cholec80 import (
    ARCHIVE_SHA256, ENCODERS, VALIDATION, read_questions, score,
)
from surgiverse.models import answer
from surgiverse.models.bundle import normalize


def refit(archive, folder, encoder, output):
    if hashlib.sha256(archive.read_bytes()).hexdigest() != ARCHIVE_SHA256:
        raise ValueError("Unexpected classification archive")
    by_video = read_questions(archive)
    rows, features = [], []
    pool = ENCODERS[encoder][1]
    for video in range(1, 41):
        group = by_video[video]
        with np.load(folder / f"video{video:02d}.npz", allow_pickle=False) as data:
            x = data[pool]
            if x.shape != (len(data["labels"]), 1024):
                raise ValueError(f"Unexpected feature shape on video {video}")
            features.append(x[[r["second"] for r in group]])
        rows.extend(group)
    x = np.concatenate(features).astype(np.float32)
    val = np.isin([r["video"] for r in rows], VALIDATION)
    if (len(rows), val.sum()) != (43182, 9096):
        raise ValueError("Unexpected split")
    predictions = score(rows, ~val, val, encoder, normalize(x), output)
    held = [row for row, use in zip(rows, val) if use]
    reloaded = answer(output, [r["question"] for r in held], x[val])
    if reloaded != predictions.tolist():
        raise ValueError("Saved model predictions differ")
    counts = {}
    for row, pred in zip(held, predictions, strict=True):
        item = counts.setdefault(row["video"], {"correct": 0, "n": 0})
        item["n"] += 1
        item["correct"] += int(row["answer"] == pred)
    correct = sum(v["correct"] for v in counts.values())
    print(encoder, correct, "/", len(held))
    (output / "validation.json").write_text(json.dumps(counts, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--encoder", choices=ENCODERS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    refit(args.archive, args.features, args.encoder, args.output)
