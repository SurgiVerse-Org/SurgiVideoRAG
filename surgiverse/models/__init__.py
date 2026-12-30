"""Inference from frozen features using exported heads."""
import numpy as np

from .bundle import load_bundle, normalize


def answer(folder, questions, features):
    """Batch of templates and [N,D] ridge features or [N,T,D] attention windows."""
    config, weights = load_bundle(folder)
    if config["task"] != "cholec80":
        raise ValueError("Expected a Cholec80 VQA head")
    q = np.asarray([" ".join(t.lower().split()) for t in questions])
    x = normalize(features)
    if len(q) != len(x) or x.shape[-1] != config["dimension"]:
        raise ValueError("Feature shape mismatch")
    from .ridge import predict
    return predict(config["templates"], weights, q, x).tolist()


def rerank(folder, queries, bank, labels):
    """Return query-by-reference scores. Caller supplies the correct outer training bank."""
    from .retrieval import predict, scores_for
    config, weights = load_bundle(folder)
    if config["task"] != "m2cai16":
        raise ValueError("Expected an M2CAI16 reranker")
    q = normalize(queries)
    head = predict(q, (weights["mean"], weights["target_mean"], weights["coef"]))
    return scores_for(q, normalize(bank), np.asarray(labels), head, config["settings"]["strength"])
