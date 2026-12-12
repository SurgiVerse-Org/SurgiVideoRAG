"""Nested video-grouped ridge reranking on M2CAI16 phase QA.

For each outer query-video fold, choose the ridge hyperparameters using only
inner grouped folds from the other QA videos. The reference bank and ridge
fit for the outer score contain only outer-training videos. No question-video
labels or embeddings enter either operation.
"""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
# Fix the same pools selected on Cholec80 before evaluating M2CAI16.
ENCODERS = {
    "dinov3": ("assembled", "cls"),
    "videoprism": ("videoprism_assembled", "vp_mean"),
    "surgmotion": ("surgmotion_assembled", "max"),
}
PHASES = (
    "TrocarPlacement", "Preparation", "CalotTriangleDissection",
    "ClippingCutting", "GallbladderDissection", "GallbladderPackaging",
    "CleaningCoagulation", "GallbladderRetraction",
)
ALPHAS = (0.01, 0.1, 1.0, 10.0)
STRENGTHS = (0.03, 0.1, 0.3)


def load_data(encoder, dense_root, qa_path):
    folder, pool = ENCODERS[encoder]
    dense = dense_root / folder
    manifest = json.loads((dense / "run_manifest.json").read_text())
    if manifest.get("status") != "complete" or manifest.get("total_videos") != 27:
        raise ValueError(f"Expected complete {encoder} bank for all 27 training videos")
    qa_bytes = qa_path.read_bytes()
    if hashlib.sha256(qa_bytes).hexdigest() != manifest["qa_sha256"]:
        raise ValueError(f"QA checksum does not match the {encoder} bank manifest")
    xs, ys = {}, {}
    for case in range(1, 28):
        vid = f"workflow_video_{case:02d}"
        with np.load(dense / f"{vid}.npz", allow_pickle=False) as z:
            x = z[pool].astype(np.float32)
            y = z["labels"].astype(np.int8)
        if encoder != "dinov3":
            with np.load(dense_root / "assembled" / f"{vid}.npz", allow_pickle=False) as ref:
                if not np.array_equal(y, ref["labels"]):
                    raise ValueError(f"{encoder} phase labels differ from DINOv3 for {vid}")
        x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
        if x.shape != (len(y), 1024) or not np.isfinite(x).all():
            raise ValueError(f"Invalid {encoder} {pool} features for {vid}")
        xs[vid], ys[vid] = x, y
    if sum(map(len, ys.values())) != manifest["total_seconds"]:
        raise ValueError(f"Duration does not match the {encoder} bank manifest")
    qa_rows = [json.loads(line) for line in qa_bytes.splitlines() if line.strip()]
    qa = [row for row in qa_rows if row.get("task") == "phase_mcq"]
    if len(qa) != 92:
        raise ValueError(f"Expected 92 phase questions, got {len(qa)}")
    return xs, ys, qa


def fit_ridge(x, y, balanced):
    onehot = np.eye(len(PHASES), dtype=np.float64)[y]
    counts = np.bincount(y, minlength=len(PHASES))
    if np.any(counts == 0):
        raise ValueError("Ridge training bank lacks a phase")
    weights = (len(y) / (len(PHASES) * counts[y]) if balanced
               else np.ones(len(y), dtype=np.float64))
    mean = np.average(x, axis=0, weights=weights)
    target_mean = np.average(onehot, axis=0, weights=weights)
    xc = x.astype(np.float64) - mean
    yc = onehot - target_mean
    gram = xc.T @ (xc * weights[:, None])
    rhs = xc.T @ (yc * weights[:, None])
    eig, vec = np.linalg.eigh(gram)
    eig = np.maximum(eig, 0.0)
    projected = vec.T @ rhs
    return {alpha: (mean, target_mean,
                    vec @ (projected / (eig[:, None] + alpha)))
            for alpha in ALPHAS}


def predict(x, model):
    mean, target_mean, coef = model
    return (x.astype(np.float64) - mean) @ coef + target_mean


def macro_recall(pred, gold):
    recalls = [float(np.mean(pred[gold == p] == p))
               for p in range(len(PHASES)) if np.any(gold == p)]
    return float(np.mean(recalls))


def top5(scores):
    return np.argsort(-scores, axis=1, kind="stable")[:, :5]


def build_bank(cases, xs, ys):
    return (np.concatenate([xs[c] for c in cases], axis=0),
            np.concatenate([ys[c] for c in cases]),
            np.concatenate([np.full(len(ys[c]), c, dtype=object) for c in cases]),
            np.concatenate([np.arange(len(ys[c]), dtype=np.int32) for c in cases]))


def query_batch(rows, xs, ys):
    qx, gold, secs = [], [], []
    for row in rows:
        c = row["video_id"]
        sec = int(np.clip(round(float(row["query_time"])), 0, len(ys[c]) - 1))
        qx.append(xs[c][sec]); gold.append(int(ys[c][sec])); secs.append(sec)
    return np.stack(qx), np.asarray(gold, dtype=np.int8), secs


def scores_for(qx, bank, by, head_scores=None, strength=0.0):
    scores = qx @ bank.T
    if head_scores is not None and strength:
        scores = scores + strength * head_scores[:, by]
    return scores


def choose_setting(train_cases, qa_by_case, xs, ys, inner_folds=4):
    ordered = sorted(train_cases)
    folds = [ordered[i::inner_folds] for i in range(inner_folds)]
    fold_predictions = defaultdict(list)
    fold_gold = defaultdict(list)
    for val_cases in folds:
        if not val_cases:
            continue
        fit_cases = [c for c in ordered if c not in val_cases]
        bx, by, _, _ = build_bank(fit_cases, xs, ys)
        vrows = [r for c in val_cases for r in qa_by_case.get(c, [])]
        if not vrows:
            continue
        qx, gold, _ = query_batch(vrows, xs, ys)
        cosine = qx @ bx.T
        cosine_order = top5(cosine)
        fold_predictions[(None, False, 0.0)].extend(by[cosine_order[:, 0]].tolist())
        fold_gold[(None, False, 0.0)].extend(gold.tolist())
        for balanced in (False, True):
            heads = fit_ridge(bx, by, balanced)
            for alpha, model in heads.items():
                head = predict(qx, model)
                for strength in STRENGTHS:
                    order = top5(cosine + strength * head[:, by])
                    key = (alpha, balanced, strength)
                    fold_predictions[key].extend(by[order[:, 0]].tolist())
                    fold_gold[key].extend(gold.tolist())
    candidates = []
    for key, pred in fold_predictions.items():
        gold = np.asarray(fold_gold[key], dtype=np.int8)
        pred = np.asarray(pred, dtype=np.int8)
        candidates.append({"setting": key,
                           "macro_recall": macro_recall(pred, gold),
                           "top1_accuracy": float(np.mean(pred == gold))})
    # Raw cosine is deliberately excluded from ridge parameter selection.
    ridge_candidates = [x for x in candidates if x["setting"][0] is not None]
    selected = max(ridge_candidates,
                   key=lambda x: (x["macro_recall"], x["top1_accuracy"]))
    selected["setting"] = {
        "alpha": selected["setting"][0],
        "balanced": selected["setting"][1],
        "strength": selected["setting"][2],
    }
    baseline = next(x for x in candidates if x["setting"][0] is None)
    baseline["setting"] = "cosine"
    return selected, {"inner_candidates": candidates,
                      "inner_cosine": baseline}


def main(encoder="dinov3", out=None, workspace=ROOT):
    paper = workspace / "results/paper-benchmark"
    dense_root = paper / "m2cai16-dense"
    out = out if out is not None else dense_root / f"{encoder}_ridge_cv"
    xs, ys, qa = load_data(encoder, dense_root, paper / "m2cai16-qa/M2CAI16-Workflow.jsonl")
    qa_by_case = defaultdict(list)
    for row in qa:
        qa_by_case[row["video_id"]].append(row)
    qa_cases = sorted(qa_by_case)
    outer_folds = [qa_cases[i::5] for i in range(5)]
    all_rows = []
    selections = []
    for fold_i, test_cases in enumerate(outer_folds):
        train_cases = [c for c in qa_cases if c not in test_cases]
        selected, selection_detail = choose_setting(train_cases, qa_by_case, xs, ys)
        settings = selected["setting"]
        bank_cases = sorted(xs.keys() - set(test_cases))
        bx, by, bcase, bsec = build_bank(bank_cases, xs, ys)
        model = fit_ridge(bx, by, settings["balanced"])[settings["alpha"]]
        test_rows = [r for c in test_cases for r in qa_by_case[c]]
        qx, gold, secs = query_batch(test_rows, xs, ys)
        head = predict(qx, model)
        raw_scores = qx @ bx.T
        adapted_scores = scores_for(qx, bx, by, head, settings["strength"])
        raw_order = top5(raw_scores)
        adapted_order = top5(adapted_scores)
        for i, row in enumerate(test_rows):
            refs = []
            for rank, j in enumerate(adapted_order[i]):
                phase = int(by[j])
                refs.append({"rank": rank + 1, "video_id": str(bcase[j]),
                             "second": int(bsec[j]), "phase_id": phase,
                             "phase": PHASES[phase],
                             "similarity": float(adapted_scores[i, j])})
            all_rows.append({
                "sample_id": row["sample_id"], "video_id": row["video_id"],
                "query_time": float(row["query_time"]),
                "query_second": int(secs[i]), "query_phase": PHASES[int(gold[i])],
                "query_phase_id": int(gold[i]),
                "raw_top1_phase": PHASES[int(by[raw_order[i, 0]])],
                "raw_top1_correct": int(int(by[raw_order[i, 0]]) == gold[i]),
                "top1_phase": PHASES[int(by[adapted_order[i, 0]])],
                "top1_correct": int(int(by[adapted_order[i, 0]]) == gold[i]),
                "retrieved": refs,
                "bank_excludes_query_video": True,
                "outer_fold": fold_i,
                "ridge_setting": settings,
            })
        selections.append({"outer_fold": fold_i,
                           "test_videos": test_cases,
                           "train_videos_for_selection": train_cases,
                           "selected": selected,
                           "selection_detail": selection_detail})
        print("outer fold", fold_i, "setting", settings, "n", len(test_rows), flush=True)
    all_rows.sort(key=lambda r: r["sample_id"])
    if len(all_rows) != 92 or len({r["sample_id"] for r in all_rows}) != 92:
        raise ValueError("Outer CV did not predict each QA row exactly once")
    gold = np.asarray([PHASES.index(r["query_phase"]) for r in all_rows])
    raw = np.asarray([PHASES.index(r["raw_top1_phase"]) for r in all_rows])
    pred = np.asarray([PHASES.index(r["top1_phase"]) for r in all_rows])
    baseline_acc = float(np.mean(raw == gold))
    adapted_acc = float(np.mean(pred == gold))
    phase_metrics = {}
    for phase_id, phase in enumerate(PHASES):
        mask = gold == phase_id
        if np.any(mask):
            phase_metrics[phase] = {
                "n": int(mask.sum()),
                "raw_cosine_recall": float(np.mean(raw[mask] == gold[mask])),
                "ridge_recall": float(np.mean(pred[mask] == gold[mask])),
            }
    per_video = defaultdict(list)
    for row in all_rows:
        per_video[row["video_id"]].append(row)
    rng = np.random.default_rng(20261116)
    videos = sorted(per_video)
    bootstrap = []
    for _ in range(20000):
        sample = rng.choice(videos, size=len(videos), replace=True)
        bootstrap.append(np.mean([d for v in sample for d in
                                  [int(r["top1_correct"]) - int(r["raw_top1_correct"])
                                   for r in per_video[v]]]))
    summary = {
        "n_queries": len(all_rows), "videos": len(videos),
        "encoder": encoder,
        "pool": ENCODERS[encoder][1],
        "protocol": "nested five-fold video-grouped CV on QA-bearing videos; the whole outer test fold is excluded from ridge fitting, hyperparameter selection, and retrieval bank",
        "raw_cosine_top1_accuracy_outer_cv": baseline_acc,
        "ridge_adapted_top1_accuracy_outer_cv": adapted_acc,
        "raw_cosine_macro_phase_recall_outer_cv": float(np.mean(
            [x["raw_cosine_recall"] for x in phase_metrics.values()])),
        "ridge_macro_phase_recall_outer_cv": float(np.mean(
            [x["ridge_recall"] for x in phase_metrics.values()])),
        "per_phase_recall": phase_metrics,
        "ridge_minus_cosine_percentage_points": 100 * (adapted_acc - baseline_acc),
        "paired_video_cluster_bootstrap_95_ci_pp": [
            float(x * 100) for x in np.quantile(bootstrap, [0.025, 0.975])],
        "paired_ridge_wins": int(np.sum((pred == gold) & (raw != gold))),
        "paired_ridge_losses": int(np.sum((pred != gold) & (raw == gold))),
        "paired_ties": int(np.sum((pred == gold) == (raw == gold))),
        "selected_settings_by_outer_fold": [x["selected"]["setting"] for x in selections],
        "note": "Diagnostic cross-validation on the 27-video training subset only; not official test-set performance. Luna labels are not used in ridge selection.",
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out / "predictions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in all_rows))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoder", choices=ENCODERS, default="dinov3")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workspace", type=Path, default=ROOT,
                        help="Local directory containing results/paper-benchmark/")
    args = parser.parse_args()
    main(args.encoder, args.output, args.workspace)
