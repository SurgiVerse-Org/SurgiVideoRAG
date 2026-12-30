<div align="center">
<h1>SurgiVideoRAG: Retrieval-Augmented Question Answering over Surgical Video</h1>

<a href="https://arxiv.org/abs/2602.05638"><img src='https://img.shields.io/badge/arXiv-2602.05638-b31b1b' alt='arXiv'></a>
<a href="https://github.com/the3miaphysite3engineer3/SurgiVideoRAG"><img src='https://img.shields.io/badge/GitHub-Repository-blue' alt='GitHub'></a>
<a href="https://huggingface.co/georgtawadrous/SurgiVideoRAG"><img src='https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Models-yellow' alt='HuggingFace'></a>
<a href="https://surgiverse-web.vercel.app/publications"><img src='https://img.shields.io/badge/SurgiVerse-Publications-4A90D9' alt='Publications'></a>

</div>

![SurgiVideoRAG Cover](assets/cover-banner.jpg)

**SurgiVideoRAG** is a retrieval-augmented question answering system over surgical video. A frame is embedded with a surgical video foundation model (DINOv3-L, SurgMotion-L, or VideoPrism-L), retrieved against a vector store of captioned clips, augmented with stored captions and QA context, and answered by a frontier vision-language model. All learned heads (ridge classifiers, ridge rerankers, and attention heads) are published on HuggingFace as portable safetensors bundles.

## Model Summary

SurgiVideoRAG is a modular, retrieval-augmented pipeline for surgical video understanding. It combines frozen video foundation encoders with lightweight learned heads (ridge classifiers and attention heads) to answer questions about surgical procedures. The system operates in two modes:

1. **Cholec80-VQA** — Frame-level visual question answering using per-template ridge classifiers on frozen features
2. **M2CAI16 Phase Retrieval** — Phase-aware retrieval using ridge rerankers to find relevant video clips
3. **SSG-VQA on CholecT45** — Structured question answering with attention heads over DINOv3 patch grids

Key innovations:
- **Frozen encoder + lightweight head** — no fine-tuning of foundation models; only small heads are trained
- **Per-template ridge classifiers** — one linear decision function per normalized question template
- **Phase-aware ridge reranking** — adds a fitted phase-dependent bias to cosine similarity for clip retrieval
- **Patch & window attention** — spatial (PatchAttention) and temporal (WindowAttention) attention over frozen DINOv3 features
- **Portable safetensors bundles** — all heads are checksummed, versioned, and loadable without pickle

## Model Variants

| Component | Encoder | Parameters | Task |
|-----------|---------|------------|------|
| Ridge classifier | DINOv3-L / SurgMotion-L / VideoPrism-L | ~300M (frozen) + small head | Cholec80-VQA |
| Ridge reranker | DINOv3-L / SurgMotion-L / VideoPrism-L | ~300M (frozen) + small head | M2CAI16 phase retrieval |
| PatchAttention | DINOv3-L | ~300M (frozen) + ~2M head | SSG-VQA (spatial) |
| WindowAttention | DINOv3-L | ~300M (frozen) + ~3M head | SSG-VQA (temporal + structured) |

## Performance Highlights

### Cholec80-VQA (9,096 validation questions on 8 held-out videos)

| Configuration | Correct / 9,096 | Exact match | Gain over question-only |
| --- | ---: | ---: | ---: |
| Question only | 7,582 | 83.36% | — |
| DINOv3-L | 8,131 | 89.39% | +6.04 pp |
| VideoPrism-L | 7,788 | 85.62% | +2.26 pp |
| SurgMotion-L | 7,955 | 87.46% | +4.10 pp |

### M2CAI16 ridge retrieval (92 phase questions, 5-fold cross-validation)

| Encoder and pooling | Raw cosine top-1 | Ridge top-1 | Paired gain |
| --- | ---: | ---: | ---: |
| DINOv3-L CLS | 59.8% (55/92) | 79.3% (73/92) | +19.6 pp |
| VideoPrism-L mean | 68.5% (63/92) | 78.3% (72/92) | +9.8 pp |
| SurgMotion-L max | 73.9% (68/92) | 83.7% (77/92) | +9.8 pp |

### SSG-VQA on CholecT45 (7,252 development questions)

| Base encoder | Base exact match | Oracle-box fusion exact match |
| --- | ---: | ---: |
| DINOv3-L | 64.69% (4,691/7,252) | 69.75% (5,058/7,252) |
| VideoPrism-L | 61.87% (4,487/7,252) | 67.57% (4,900/7,252) |
| SurgMotion-L | 60.20% (4,366/7,252) | 66.64% (4,833/7,252) |

### SSG-VQA attention heads (individual seeds, 7,252 questions)

| Head | Correct / 7,252 | Best epoch |
|------|---:|---:|
| general-42 | 4,567 / 7,252 | 22 |
| general-43 | 4,607 / 7,252 | 25 |
| general-44 | 4,523 / 7,252 | 32 |
| general-45 | 4,550 / 7,252 | 19 |
| structured-42 | 4,547 / 7,252 | 22 |
| structured-43 | 4,568 / 7,252 | 32 |
| structured-44 | 4,557 / 7,252 | 31 |
| structured-45 | 4,521 / 7,252 | 35 |
| patch | 19,377 / 32,873 | — |

## Architecture

SurgiVideoRAG builds on frozen video foundation encoders with the following pipeline:

1. **Video Encoder (ViT)** — processes surgical video frames into 1024-dim feature vectors (DINOv3-L, SurgMotion-L, or VideoPrism-L)
2. **Ridge Head** — per-template linear classifier (Cholec80-VQA) or phase-aware reranker (M2CAI16)
3. **Attention Head** — PatchAttention (spatial attention over DINOv3 patch grids) or WindowAttention (temporal window attention with structured outputs)
4. **VQA Decoder** — decodes attention outputs into answers (phase, tool presence, counts, anatomical structures)

The model learns without fine-tuning foundation encoders, relying entirely on frozen features and lightweight heads. All heads are exported as portable safetensors bundles with SHA-256 checksums.

## Quick Start

- **Setup**: [Environment Installation](#environment-installation)
- **Data**: [Data Preparation](#data-preparation)
- **Evaluate**: [Run Evaluations](#run-evaluations)
- **Models**: [HuggingFace Models](#huggingface-models)

## Project Structure

```
surgiverse-ai/
├── surgiverse/                 # Core Python package
│   ├── models/                 # Ridge, retrieval, attention, bundle I/O
│   │   ├── ridge.py            # Per-template ridge classifier
│   │   ├── retrieval.py        # Phase-aware ridge reranker
│   │   ├── attention.py        # PatchAttention & WindowAttention
│   │   └── bundle.py           # Portable safetensors bundles
│   ├── experiments/            # Evaluation scripts
│   │   ├── cholec80.py         # Cholec80-VQA classification
│   │   ├── cholec80_refit.py   # Rebuild Cholec80 head from features
│   │   └── m2cai16.py          # M2CAI16 ridge retrieval
│   └── verify.py               # Offline evidence audit
├── tests/                      # Unit tests
├── results/                    # Published aggregate results (JSON)
├── paper/                      # Manuscript (LaTeX + PDF)
├── surgvideorag/               # Benchmark harnesses & data
├── surgivideorag-vs-surgmotion/ # Product project & webapp
├── surgimotion/                # SurgMotion dataset builder
├── config/                     # Runtime config
├── docs/                       # Documentation
├── requirements.txt            # Python dependencies
├── setup.py                    # pip install -e .
└── README.md
```

## Environment Installation

```bash
conda create -n SurgiVerse python=3.12 -y
conda activate SurgiVerse

pip install -e .
```

Or install dependencies directly:

```bash
pip install -r requirements.txt
```

## Data Preparation

The evaluators expect a local research workspace containing:
- **Cholec80-VQA**: classification archive, per-frame labels, frozen feature banks
- **M2CAI16**: QA JSONL and per-encoder feature banks with run manifests
- **SSG-VQA**: CholecT45 features and question files

See `results/README.md` for detailed input descriptions and checksums.

## Run Evaluations

```bash
# Cholec80-VQA classification
python -m surgiverse.experiments.cholec80 --workspace /path/to/workspace

# M2CAI16 ridge retrieval
python -m surgiverse.experiments.m2cai16 --workspace /path/to/workspace --encoder dinov3
python -m surgiverse.experiments.m2cai16 --workspace /path/to/workspace --encoder videoprism
python -m surgiverse.experiments.m2cai16 --workspace /path/to/workspace --encoder surgmotion

# Offline evidence audit (no data needed)
python -m surgiverse.verify
```

## HuggingFace Models

All learned heads are published as portable safetensors bundles:

**Repository**: [georgtawadrous/SurgiVideoRAG](https://huggingface.co/georgtawadrous/SurgiVideoRAG)

| Contents | Description |
| --- | --- |
| `attention.py` | PatchAttention & WindowAttention model definitions |
| `inference.py` | Ridge reranking inference code |
| `patch/` | PatchAttention head (spatial attention) |
| `general-{42..45}/` | WindowAttention general heads (4 seeds) |
| `structured-{42..45}/` | WindowAttention structured heads (4 seeds) |
| `surgmotion/fold-{0..4}/` | SurgMotion-L ridge rerankers (5 folds) |
| `videoprism/fold-{0..4}/` | VideoPrism-L ridge rerankers (5 folds) |

### Loading a model

```python
# Attention head
from attention import load_head
model, config = load_head("general-42")

# Ridge bundle
from bundle import load_bundle
config, weights = load_bundle("surgmotion/fold-0")
```

### Download from Hugging Face Hub

```python
from huggingface_hub import snapshot_download

path = snapshot_download("georgtawadrous/SurgiVideoRAG")
print(path)
```

## Workflow Overview

The complete SurgiVideoRAG pipeline operates as follows:

### 1. Feature Extraction
Surgical video frames are processed by frozen foundation encoders (DINOv3-L, SurgMotion-L, VideoPrism-L) to produce 1024-dim feature vectors. No encoder fine-tuning is performed.

### 2. Cholec80-VQA (Frame-level QA)
- Input: 9,096 validation questions on 8 held-out videos
- A ridge classifier per normalized question template uses frozen, unit-normalized visual features
- Question-only baseline gives the most frequent answer to that template in training
- Gains are paired percentage-point differences with 95% CI from 20,000 video-cluster bootstrap draws

### 3. M2CAI16 Phase Retrieval
- Input: 92 phase questions across 25 query videos, 27 training videos as reference bank
- Five outer video folds for cross-validation; four inner folds for hyperparameter selection
- Raw cosine similarity + ridge-adapted phase prediction
- Ridge reranker adds a fitted phase-dependent bias to cosine similarity

### 4. SSG-VQA on CholecT45
- Input: 7,252 development questions
- PatchAttention: spatial attention over DINOv3 patch grids (single-frame)
- WindowAttention: temporal window attention (5 frames) with structured outputs
- Oracle-box fusion: combines object-name and location heads using dataset-provided boxes
- Four random seeds (42-45) for robustness

### 5. Verification
```bash
python -m unittest tests.test_models    # Unit tests
python -m surgiverse.verify             # Aggregate consistency checks
```

## Intended Use

SurgiVideoRAG is designed for:

- **Surgical video question answering** — answering questions about surgical procedures from video
- **Phase recognition** — identifying surgical phases from video clips
- **Retrieval-augmented generation** — retrieving relevant clips for VLM-based answering
- **Research benchmarking** — standardized evaluation of surgical video understanding
- **Downstream fine-tuning** — feature extraction backbone for surgical vision tasks

## Limitations

- Performance may vary on surgical domains not represented in training data
- Frame-level predictions may exhibit temporal fragmentation without post-processing smoothing
- Requires GPU for inference; not optimized for edge deployment
- DINOv3 ridge models must be regenerated from feature banks (not included in HF release)
- Research use only; no clinical validation

## Verify Reproducibility

```bash
python -m unittest tests.test_models
python -m surgiverse.verify
```

## Acknowledgement

This project builds on [V-JEPA 2](https://github.com/facebookresearch/vjepa2), [DINOv3](https://github.com/facebookresearch/dinov3), [SurgMotion](https://github.com/CAIR-HKISI/SurgMotion), and [VideoPrism](https://github.com/google-deepmind/videoprism). We thank the authors of these works for their open-source contributions.

## Citation

If you find SurgiVideoRAG useful, please cite:

```bibtex
@misc{surgivideorag2026,
      title={SurgiVideoRAG: Retrieval-Augmented Question Answering over Surgical Video},
      author={George Tawadrous},
      year={2026},
      url={https://github.com/the3miaphysite3engineer3/SurgiVideoRAG},
}
```

---

<div align="center">

**SurgiVideoRAG Research**

[GitHub](https://github.com/the3miaphysite3engineer3/SurgiVideoRAG) | [HuggingFace](https://huggingface.co/georgtawadrous/SurgiVideoRAG) | [Publications](https://surgiverse-web.vercel.app/publications)

</div>
