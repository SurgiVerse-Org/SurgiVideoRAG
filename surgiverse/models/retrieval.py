"""Phase-aware ridge reranking for normalized feature banks."""
import numpy as np

PHASES = (
    "TrocarPlacement", "Preparation", "CalotTriangleDissection",
    "ClippingCutting", "GallbladderDissection", "GallbladderPackaging",
    "CleaningCoagulation", "GallbladderRetraction",
)
ALPHAS = (0.01, 0.1, 1.0, 10.0)
STRENGTHS = (0.03, 0.1, 0.3)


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


def scores_for(qx, bank, by, head_scores=None, strength=0.0):
    scores = qx @ bank.T
    if head_scores is not None and strength:
        scores = scores + strength * head_scores[:, by]
    return scores
