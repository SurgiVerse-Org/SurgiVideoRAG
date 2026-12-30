#!/usr/bin/env python3
"""Evaluate the released Surgical-VQA classification split on frozen features."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np
from surgiverse.models import ridge
from surgiverse.models.bundle import save_bundle

ROOT = Path(__file__).resolve().parents[2]
VALIDATION = (5, 11, 12, 17, 19, 26, 27, 31)
ENCODERS = {
    'dinov3': ('dino-train/dense_dino', 'cls'),
    'videoprism': ('vp-train-all/dense_videoprism', 'vp_mean'),
    'surgmotion': ('surgmotion-probe-train', 'max'),
}
ARCHIVE_SHA256 = '7ad6bc84a558f7563a3ce83bd9584f0eddf4def60ef0e0345e731da138a89a15'
PHASE_QUESTION = 'what is the phase of image?'


def read_questions(archive):
    by_video = defaultdict(list)
    with ZipFile(archive) as source:
        for name in sorted(source.namelist()):
            match = re.fullmatch(r'Classification/(\d+)/(\d+)_QA\.txt', name)
            if not match:
                continue
            video, frame = map(int, match.groups())
            # The released classification dataloader samples every 100th frame.
            if frame % 100:
                continue
            for i, line in enumerate(source.read(name).decode().splitlines()):
                if line.strip():
                    question, answer = line.rsplit('|', maxsplit=1)
                    by_video[video].append({
                        'id': f'{video:02d}:{frame}:{i}',
                        'video': video, 'frame': frame, 'second': frame // 25,
                        'question': ' '.join(question.lower().split()), 'answer': answer.strip(),
                    })
    return by_video


def parse_questions(archive, annotation_dir):
    by_video = read_questions(archive)
    phase_checks = 0
    for video, rows in by_video.items():
        annotation = annotation_dir / f'video{video:02d}-phase.txt'
        labels = annotation.read_text().splitlines()[1:]
        for row in rows:
            if row['question'] == PHASE_QUESTION:
                original_frame, phase = labels[row['frame']].split('\t')
                normalized = re.sub('[^a-z]', '', phase.lower())
                if int(original_frame) != row['frame'] or normalized != re.sub('[^a-z]', '', row['answer']):
                    raise ValueError(f'Phase label mismatch on {row["id"]}')
                phase_checks += 1
    if set(by_video) != set(range(1, 41)) or phase_checks != 4876:
        raise ValueError('Unexpected Cholec80-VQA video or phase-question coverage')
    return by_video


def load_features(by_video, encoder, dense):
    folder, pool = ENCODERS[encoder]
    clips = []
    for video, rows in sorted(by_video.items()):
        filename = f'video{video:02d}.npz'
        with np.load(dense / folder / filename, allow_pickle=False) as data:
            values = data[pool]
            labels = data['labels']
            if encoder != 'dinov3':
                with np.load(dense / ENCODERS['dinov3'][0] / filename, allow_pickle=False) as ref:
                    if not np.array_equal(labels, ref['labels']):
                        raise ValueError(f'{encoder} timeline labels differ for video {video}')
            query_seconds = np.array([row['second'] for row in rows])
            if values.shape != (len(labels), 1024) or query_seconds.max() >= len(labels):
                raise ValueError(f'{encoder} feature coverage mismatch for video {video}')
            clips.append(values[query_seconds].astype(np.float32))
    x = np.concatenate(clips)
    scale = np.linalg.norm(x, axis=1, keepdims=True)
    if not np.isfinite(x).all() or np.any(scale <= 0):
        raise ValueError(f'Invalid {encoder} features')
    return x / scale


def score(rows, train, val, encoder, features, folder=None):
    answers = np.array([r["answer"] for r in rows])
    questions = np.array([r["question"] for r in rows])
    templates, weights = ridge.fit(questions[train], answers[train],
                                   features[train] if features is not None else None)
    if folder is not None and features is not None:
        save_bundle(folder, {
            "task": "cholec80", "architecture": "ridge", "encoder": encoder,
            "dimension": features.shape[1], "pool": ENCODERS[encoder][1],
            "validation_videos": VALIDATION, "templates": templates,
            "annotation_sha256": ARCHIVE_SHA256,
        }, weights)
    return ridge.predict(templates, weights, questions[val],
                         features[val] if features is not None else None)


def main(workspace, archive=None, out=None):
    benchmark = workspace / 'results/paper-benchmark'
    archive = archive if archive is not None else workspace / 'data/cholec80-vqa/Classification.zip'
    out = out if out is not None else benchmark / 'cholec80-vqa'
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    if digest != ARCHIVE_SHA256:
        raise ValueError('Cholec80-VQA classification archive checksum mismatch')
    by_video = parse_questions(archive, workspace / 'data/cholec80-labels/phase_annotations')
    rows = [row for _, group in sorted(by_video.items()) for row in group]
    val = np.isin([r['video'] for r in rows], VALIDATION)
    train = ~val
    if (int(train.sum()), int(val.sum())) != (34086, 9096):
        raise ValueError('Unexpected counts on the published split')
    held_out = [row for row, use in zip(rows, val) if use]
    gold = np.array([row['answer'] for row in held_out])
    video = np.array([row['video'] for row in held_out])
    groups = {v: video == v for v in VALIDATION}
    bootstrap = np.random.default_rng(20261212).integers(
        0, len(VALIDATION), (20000, len(VALIDATION)))
    boot_sizes = np.array([mask.sum() for mask in groups.values()])[bootstrap].sum(axis=1)
    outcomes = {}
    metrics = {}
    for encoder in ('question_only', *ENCODERS):
        x = load_features(by_video, encoder, benchmark / 'dense-phase') if encoder in ENCODERS else None
        pred = score(rows, train, val, encoder, x, out / "models" / encoder)
        outcomes[encoder] = pred
        correct = pred == gold
        by_video_correct = np.array([correct[mask].sum() for mask in groups.values()])
        difference = correct.astype(int) - (outcomes['question_only'] == gold)
        by_video_delta = np.array([difference[mask].sum() for mask in groups.values()])
        metrics[encoder] = {
            'correct': int(correct.sum()),
            'accuracy': float(correct.mean()),
            'video_bootstrap_ci95': np.quantile(
                by_video_correct[bootstrap].sum(axis=1) / boot_sizes, [.025, .975]).tolist(),
            'gain_over_question_only_pp': float(100 * difference.mean()),
            'paired_gain_ci95_pp': np.quantile(
                100 * by_video_delta[bootstrap].sum(axis=1) / boot_sizes, [.025, .975]).tolist(),
        }
        print(encoder, metrics[encoder], flush=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'summary.json').write_text(json.dumps({
        'annotation_sha256': digest, 'validation_videos': list(VALIDATION),
        'training_questions': int(train.sum()), 'validation_questions': int(val.sum()),
        'validation_frames': len({(r['video'], r['frame']) for r in held_out}),
        'phase_annotations_matched': 4876,
        'method': 'L2-normalized frozen features, separate ridge classifier per normalized question template, alpha=1; question-only uses the training answer mode per template',
        'pools': {name: pool for name, (_, pool) in ENCODERS.items()},
        'metrics': metrics,
    }, indent=2) + '\n')
    with (out / 'predictions.jsonl').open('w') as stream:
        for i, row in enumerate(held_out):
            predicted = {name: str(values[i]) for name, values in outcomes.items()}
            stream.write(json.dumps({**row, 'predictions': predicted}) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', type=Path, default=ROOT,
                        help='Local directory containing data/ and results/paper-benchmark/')
    parser.add_argument('--archive', type=Path, help='Override the classification archive path')
    parser.add_argument('--output', type=Path, help='Override the output directory')
    args = parser.parse_args()
    main(args.workspace, args.archive, args.output)
