# SurgiVideoRAG manuscript evaluations

The [current paper](../../../surgivideorag-vs-surgmotion/paper/cholec80-m2cai16/README.md) reports these results alongside the [Cholec80 reviewer ablation](../review-ablation/README.md). The [SurgiVerse Publications page](https://surgiverse-web.vercel.app/publications#research) presents the results and a plain-language explanation of the ablation.

## Cholec80-VQA classification

The [published Surgical-VQA split](https://github.com/lalithjets/Surgical_VQA) contains 34,086 training questions on 32 videos and 9,096 validation questions on eight videos (5, 11, 12, 17, 19, 26, 27, 31). The validation questions cover 4,548 frames. This split evaluates question answering. The paper's separate Cholec80 phase-retrieval evaluation uses 1,515 window centers from videos 41–80.

A ridge classifier per normalized question template uses frozen, unit-normalized visual features. The question-only baseline gives the most frequent answer to that template in the training set. Gains are paired percentage-point differences with 95% intervals from 20,000 video-cluster bootstrap draws.

| Configuration | Correct / 9,096 | Exact match | Gain over question-only (95% CI) |
| --- | ---: | ---: | ---: |
| Question only | 7,582 | 83.36% | — |
| DINOv3-L | 8,131 | 89.39% | +6.04 (+3.20 to +9.45) |
| VideoPrism-L | 7,788 | 85.62% | +2.26 (+0.92 to +4.11) |
| SurgMotion-L | 7,955 | 87.46% | +4.10 (+2.04 to +6.55) |

The question-only score shows how much the benchmark's question templates and common answers reveal. The visual features improve all three scores on this split. See the [full aggregate output](cholec80-vqa.json).

## M2CAI16 ridge retrieval

The three encoders use the same 92 questions, 65 video–second pairs, 25 query videos and five outer video folds. Four inner folds select the ridge settings. Each outer test group is held out of tuning, fitting and retrieval. Raw cosine and ridge use the same outer-fold banks. These cross-validation results use videos from the official training split.

| Encoder and fixed pool | Raw cosine top-1 | Ridge top-1 | Paired gain (95% CI, pp) |
| --- | ---: | ---: | ---: |
| [DINOv3-L CLS](m2cai16-ridge-dinov3.json) | 59.8% (55/92) | 79.3% (73/92) | +19.6 (+4.1 to +35.6) |
| [VideoPrism-L mean](m2cai16-ridge-videoprism.json) | 68.5% (63/92) | 78.3% (72/92) | +9.8 (−2.2 to +20.8) |
| [SurgMotion-L max](m2cai16-ridge-surgmotion.json) | 73.9% (68/92) | 83.7% (77/92) | +9.8 (+2.3 to +18.1) |

## SSG-VQA on CholecT45

These scores use the same 7,252 development questions. DINOv3-L uses a 16-arm base ensemble and its own spatial features for fusion. The VideoPrism-L and SurgMotion-L bases use separate four-seed ensembles. Their oracle-box systems share object-name and location heads that use features from both encoders. Fusion uses dataset-provided object boxes.

| Base encoder | Base exact match | Oracle-box fusion exact match |
| --- | ---: | ---: |
| DINOv3-L | 64.69% (4,691/7,252) | 69.75% (5,058/7,252) |
| VideoPrism-L | 61.87% (4,487/7,252) | 67.57% (4,900/7,252) |
| SurgMotion-L | 60.20% (4,366/7,252) | 66.64% (4,833/7,252) |

## Reproducing the Cholec80-VQA and M2CAI16 runs

Run the evaluators from the repository root. Install NumPy for both and scikit-learn for Cholec80-VQA. Point `--workspace` at the local research workspace containing the input annotations and frozen embedding banks described below.

```sh
python surgvideorag/dino3/eval_cholec80_vqa.py --workspace /path/to/workspace
python surgvideorag/dino3/m2cai16_dinov3_ridge_retrieval.py --workspace /path/to/workspace --encoder dinov3
python surgvideorag/dino3/m2cai16_dinov3_ridge_retrieval.py --workspace /path/to/workspace --encoder videoprism
python surgvideorag/dino3/m2cai16_dinov3_ridge_retrieval.py --workspace /path/to/workspace --encoder surgmotion
```

- Cholec80-VQA inputs are the [classification archive](https://drive.google.com/file/d/19NGMgc0Wes2lHAlgBKQZWZzrgpIKjwRB/view) at `data/cholec80-vqa/Classification.zip`, the per-frame labels at `data/cholec80-labels/phase_annotations/` and the three frozen feature banks under `results/paper-benchmark/dense-phase/`. The evaluator checks the archive checksum and verifies the frame indices against the labels.
- M2CAI16 inputs are `results/paper-benchmark/m2cai16-qa/M2CAI16-Workflow.jsonl` and the `assembled/`, `videoprism_assembled/` and `surgmotion_assembled/` feature banks under `results/paper-benchmark/m2cai16-dense/`. Each bank includes a run manifest and per-video NPZ files.

The evaluators save a summary and a per-query prediction file. Use `--output` to write to a fresh directory. The repository includes the aggregate results. The evaluation inputs and per-query exports are kept in the research workspace.
