"""One fitted linear decision function per normalized question."""
from collections import Counter

import numpy as np


def fit(questions, answers, x=None):
    from sklearn.linear_model import RidgeClassifier

    templates, weights = {}, {}
    for i, question in enumerate(sorted(set(questions))):
        mask = questions == question
        counts = Counter(answers[mask])
        if x is None or len(counts) == 1:
            templates[question] = {"constant": min(counts, key=lambda a: (-counts[a], a))}
            continue
        head = RidgeClassifier(alpha=1.0, solver="lsqr", tol=1e-6)
        head.fit(x[mask], answers[mask])
        templates[question] = {"id": i, "classes": head.classes_.tolist()}
        weights[f"{i}.coef"] = np.atleast_2d(head.coef_)
        weights[f"{i}.bias"] = np.atleast_1d(head.intercept_)
    return templates, weights


def predict(templates, weights, questions, x=None):
    result = np.empty(len(questions), dtype=object)
    for question in sorted(set(questions)):
        if question not in templates:
            raise ValueError(f"Unseen question template: {question}")
        head = templates[question]
        mask = questions == question
        if "constant" in head:
            result[mask] = head["constant"]
            continue
        i = head["id"]
        scores = x[mask] @ weights[f"{i}.coef"].T + weights[f"{i}.bias"]
        index = (scores[:, 0] > 0).astype(int) if scores.shape[1] == 1 else scores.argmax(1)
        result[mask] = np.asarray(head["classes"])[index]
    return result
