<div align="center">
<h1>SurgiVideoRAG: Retrieval-Augmented Question Answering over Surgical Video</h1>

<a href="https://arxiv.org/abs/2602.05638"><img src='https://img.shields.io/badge/arXiv-2602.05638-b31b1b' alt='arXiv'></a>
<a href="https://github.com/georgtawadrous/surgiverse-ai"><img src='https://img.shields.io/badge/GitHub-Repository-blue' alt='GitHub'></a>
<a href="https://huggingface.co/georgtawadrous/SurgiVideoRAG"><img src='https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-SSG--VQA%20Models-yellow' alt='HuggingFace SSG-VQA'></a>
<a href="https://huggingface.co/georgtawadrous/SurgiVideoRAG"><img src='https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-M2CAI16%20Ridge-yellow' alt='HuggingFace Ridge'></a>

</div>

**SurgiVideoRAG** is a retrieval-augmented question answering system over surgical video. A frame is embedded with a surgical video foundation model (DINOv3-L, SurgMotion-L, or VideoPrism-L), retrieved against a vector store of captioned clips, augmented with stored captions and QA context, and answered by a frontier vision-language model.

This repository is a **research-level, reproducible** codebase: every reported number can be recomputed from cached features and exported model weights, and all learned heads are published on HuggingFace.

## Model Overview

Key components:
- **Frozen video encoders** — DINOv3-L, SurgMotion-L, VideoPrism-L extract spatiotemporal features from surgical video frames
- **Ridge classifiers** — one linear decision function per normalized question template, using frozen visual features (Cholec80-VQA)
- **Ridge rerankers** — phase-aware ridge reranking for M2CAI16 phase question answering
- **Attention heads** — PatchAttention and WindowAttention heads for SSG-VQA on CholecT45

### Architecture

1. **Video Encoder** — processes surgical video frames into feature vectors (1024-dim)
2. **Ridge Head** — per-template linear classifier or reranker, trained on frozen features
3. **Attention Head** — PatchAttention (spatial attention over DINOv3 patch grids) or WindowAttention (temporal window attention with structured outputs)
4. **VQA Decoder** — decodes attention outputs into answers (phase, tool presence, counts, anatomical structures)

### Performance Highlights

**Cholec80-VQA** (9,096 validation questions on 8 held-out videos):

| Configuration | Correct / 9,096 | Exact match | Gain over question-only |
| --- | ---: | ---: | ---: |
| Question only | 7,582 | 83.36% | — |
| DINOv3-L | 8,131 | 89.39% | +6.04 pp |
| VideoPrism-L | 7,788 | 85.62% | +2.26 pp |
| SurgMotion-L | 7,955 | 87.46% | +4.10 pp |

**M2CAI16 ridge retrieval** (92 phase questions, 5-fold cross-validation):

| Encoder | Raw cosine top-1 | Ridge top-1 | Paired gain |
| --- | ---: | ---: | ---: |
| DINOv3-L CLS | 59.8% (55/92) | 79.3% (73/92) | +19.6 pp |
| VideoPrism-L mean | 68.5% (63/92) | 78.3% (72/92) | +9.8 pp |
| SurgMotion-L max | 73.9% (68/92) | 83.7% (77/92) | +9.8 pp |

**SSG-VQA on CholecT45** (7,252 development questions):

| Base encoder | Base exact match | Oracle-box fusion exact match |
| --- | ---: | ---: |
| DINOv3-L | 64.69% (4,691/7,252) | 69.75% (5,058/7,252) |
| VideoPrism-L | 61.87% (4,487/7,252) | 67.57% (4,900/7,252) |
| SurgMotion-L | 60.20% (4,366/7,252) | 66.64% (4,833/7,252) |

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

| Repository | Contents |
| --- | --- |
| [SurgiVerse-SSG-VQA-DINOv3](https://huggingface.co/georgtawadrous/SurgiVideoRAG) | 9 attention heads (patch + 4 general + 4 structured, seeds 42-45) |
| [SurgiVerse-M2CAI16-Ridge](https://huggingface.co/georgtawadrous/SurgiVideoRAG) | 10 ridge rerankers (5 folds × 2 encoders: SurgMotion, VideoPrism) |

### Loading a model

```python
from surgiverse.models.bundle import load_bundle
from surgiverse.models.attention import load_head

# Attention head
model, config = load_head("path/to/general-42")

# Ridge bundle
config, weights = load_bundle("path/to/surgmotion/fold-0")
```

## Verify Reproducibility

```bash
python -m unittest tests.test_models
python -m surgiverse.verify
```

## Acknowledgement

This project builds on [V-JEPA 2](https://github.com/facebookresearch/vjepa2), [DINOv3](https://github.com/facebookresearch/dinov3), [SurgMotion](https://github.com/CAIR-HKISI/SurgMotion), and [VideoPrism](https://github.com/google-deepmind/videoprism). We thank the authors of these works for their open-source contributions.

## Citation

```bibtex
@misc{wu2026surgmotionvideonativefoundationmodel,
      title={SurgMotion: A Video-Native Foundation Model for Universal Understanding of Surgical Videos},
      author={Jinlin Wu and Felix Holm and Chuxi Chen and An Wang and Yaxin Hu and Xiaofan Ye and Zelin Zang and Miao Xu and Lihua Zhou and Huai Liao and Danny T. M. Chan and Ming Feng and Wai S. Poon and Hongbin Liu and Zhen Lei},
      year={2026},
      eprint={2602.05638},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2602.05638},
}
```

---

<div align="center">

**SurgiVerse AI Research**

[GitHub](https://github.com/georgtawadrous/surgiverse-ai) | [HuggingFace](https://huggingface.co/georgtawadrous) | [Paper](https://arxiv.org/abs/2602.05638)

</div>
