"""Offline evidence audit. Python standard library only."""
import csv
import json
import math
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def check(actual, expected, label):
    if not math.isclose(actual, expected, abs_tol=1e-10):
        raise ValueError(f"{label}: got {actual}, expected {expected}")


def review():
    folder = ROOT / "surgvideorag/benchmarks/review-ablation"
    with (folder / "per_query.csv").open() as stream:
        gold = {r["query_id"]: r["expected_phase"] for r in csv.DictReader(stream)}
    check(len(gold), 385, "review sample")
    for condition, expected in dict(query_only=564, labels_only=880, image_only=537, full=866).items():
        correct = 0
        for repeat in (11, 22, 33):
            seen = Counter()
            path = folder / "responses/d2a38ca75d2a" / condition / f"rep{repeat}"
            batches = sorted(path.glob("batch*.json"))
            check(len(batches), 20, "batch count")
            for batch in batches:
                r = json.loads(batch.read_text())
                if r["condition"] != condition or r["repeat"] != repeat:
                    raise ValueError(f"Incorrect batch metadata in {batch}")
                for key, pred in zip(r["queries"], r["phases"], strict=True):
                    seen[key] += 1
                    correct += gold[key] == pred
            if seen != Counter(gold.keys()):
                raise ValueError(f"Missing or duplicated queries in {path}")
        check(correct, expected, condition)
        print(f"{condition:15} {correct}/1155 = {correct / 1155:.2%}")


def summaries():
    data = json.loads((RESULTS / "cholec80-vqa.json").read_text())
    n = data["validation_questions"]
    check(n, 9096, "validation size")
    baseline = data["metrics"]["question_only"]["correct"]
    for name, correct in dict(question_only=7582, dinov3=8131, surgmotion=7955, videoprism=7788).items():
        m = data["metrics"][name]
        check(m["correct"], correct, name)
        check(m["accuracy"], correct / n, name)
        check(m["gain_over_question_only_pp"], 100 * (correct - baseline) / n, name)
        print(f"Cholec80 {name:15} {correct}/{n}")
    for name, target in dict(dinov3=(55, 73), surgmotion=(68, 77), videoprism=(63, 72)).items():
        m = json.loads((RESULTS / f"m2cai16-ridge-{name}.json").read_text())
        phases = m["per_phase_recall"].values()
        check(sum(p["n"] for p in phases), 92, name)
        check(m["n_queries"], 92, name)
        check(len(m["selected_settings_by_outer_fold"]), 5, name)
        for key, field, expected in zip(("raw_cosine", "ridge"), ("raw_cosine", "ridge_adapted"), target):
            check(sum(p["n"] * p[key + "_recall"] for p in phases), expected, name)
            check(m[field + "_top1_accuracy_outer_cv"], expected / 92, name)
        check(m["paired_ridge_wins"] - m["paired_ridge_losses"], target[1] - target[0], name)
        print(f"M2CAI16 {name:15} {target[0]}/92 -> {target[1]}/92")
    for name, m in json.loads((RESULTS / "attention.json").read_text()).items():
        if "best" in m:
            check(m["correct"] / m["n"], m["best"], name)
        print(f"SSG-VQA {name:15} {m['correct']}/{m['n']}")


if __name__ == "__main__":
    print("Recomputed from individual cached answers")
    review()
    print("Aggregate consistency checks")
    summaries()
