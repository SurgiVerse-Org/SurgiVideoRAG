import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import RidgeClassifier

from surgiverse.models import answer, rerank, ridge
from surgiverse.models.attention import PatchAttention, WindowAttention, decode, load_head
from surgiverse.models.bundle import normalize, save_bundle
from surgiverse.models.retrieval import fit_ridge, predict, scores_for


class Models(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name)
        self.x = normalize(np.random.default_rng(42).normal(size=(24, 8)))

    def test_ridge_roundtrip(self):
        questions = np.repeat(["phase", "visible", "fixed"], 8)
        labels = np.array(list("abcabcab" + "abababab" + "aaaaaaaa"))
        templates, weights = ridge.fit(questions, labels, self.x)
        save_bundle(self.path, dict(task="cholec80", dimension=8, templates=templates), weights)
        expected = []
        for start in (0, 8):
            subset = slice(start, start + 8)
            head = RidgeClassifier(alpha=1, solver="lsqr", tol=1e-6)
            head.fit(self.x[subset], labels[subset])
            expected.extend(head.predict(self.x[subset]))
        result = answer(self.path, [s.upper() + " " for s in questions], self.x)
        self.assertEqual(result, expected + ["a"] * 8)
        with self.assertRaises(ValueError):
            answer(self.path, ["unknown"], self.x[:1])

    def test_retrieval_roundtrip(self):
        labels = np.arange(24) % 8
        for balanced in (False, True):
            model = fit_ridge(self.x, labels, balanced)[.1]
            save_bundle(self.path, dict(task="m2cai16", settings={"strength": .3}),
                        dict(zip(("mean", "target_mean", "coef"), model)))
            q = self.x[:2]
            target = scores_for(q, self.x, labels, predict(q, model), .3)
            np.testing.assert_allclose(rerank(self.path, q, self.x, labels), target, atol=1e-6)

    def test_patch(self):
        config = dict(architecture="patch", words={"<pad>": 0, "<unk>": 1}, answers=["yes", "no"])
        model = PatchAttention(config).eval()
        save_bundle(self.path, config, {k: v.numpy() for k, v in model.state_dict().items()})
        saved, _ = load_head(self.path)
        x = torch.zeros(1, 196, 1024)
        torch.testing.assert_close(model(x, ["tool?"]), saved(x, ["tool?"]))
        (self.path / "model.safetensors").write_bytes(b"broken")
        with self.assertRaises(ValueError):
            load_head(self.path)

    def test_window(self):
        config = dict(structured=True, answers=["yes", "no"], entities=["clipper", "hook"])
        model = WindowAttention(config).eval()
        valid = torch.tensor([[False, False, True, True, True]])
        patches = torch.zeros(1, 5, 196, 1024)
        questions = torch.zeros(1, 384)
        with torch.no_grad():
            out = model(patches, questions, valid)
            patches[:, :2] = 10
            again = model(patches, questions, valid)
        torch.testing.assert_close(out["general"], again["general"])
        out["count"] = torch.tensor([[1., 1., -1.]])
        self.assertEqual(decode(config, out, ["How many tools?"]), ["2"])
        out["presence"] = torch.tensor([[[-1.] * 4, [1., -1., -1., -1.]]])
        self.assertEqual(decode(config, out, ["Which tools are present?"]), ["hook"])
