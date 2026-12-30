"""SSG-VQA heads for frozen DINOv3-L patch grids. Inputs are unnormalized."""
import re
from pathlib import Path
import json
import hashlib

import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load


class PatchAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.words = nn.Embedding(len(config["words"]), 128, padding_idx=0)
        self.visual = nn.Linear(1024, 128)
        self.attn = nn.MultiheadAttention(128, 4, batch_first=True)
        self.head = nn.Sequential(nn.Linear(256, 256), nn.ReLU(), nn.Dropout(.2),
                                  nn.Linear(256, len(config["answers"])))
        self.vocab = config["words"]

    def forward(self, patches, questions):
        tokens = [[self.vocab.get(w, 1) for w in re.findall("[a-z0-9]+", q.lower())]
                  for q in questions]
        ids = torch.tensor([(row + [0] * 40)[:40] for row in tokens], device=patches.device)
        mask = (ids != 0).unsqueeze(-1)
        q = (self.words(ids) * mask).sum(1) / mask.sum(1).clamp(min=1)
        v = self.visual(patches.float())
        context, _ = self.attn(q[:, None], v, v, need_weights=False)
        return self.head(torch.cat([q, context[:, 0]], dim=1))


class WindowAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        classes = len(config["answers"])
        self.q = nn.Linear(384, 128)
        self.p = nn.Linear(1024, 128)
        self.pos = nn.Linear(2, 128)
        self.off = nn.Embedding(5, 128)
        self.window_att = nn.MultiheadAttention(128, 4, batch_first=True)
        self.hidden = nn.Sequential(nn.Linear(512, 256), nn.ReLU(), nn.Dropout(.2))
        self.general = nn.Linear(256, classes)
        self.ans_proj = nn.Sequential(nn.Linear(256, 256), nn.GELU(), nn.Dropout(.1),
                                      nn.Linear(256, 256))
        self.ans_emb = nn.Parameter(torch.empty(classes, 256))
        nn.init.normal_(self.ans_emb, std=.02)
        self.ans_scale = nn.Parameter(torch.tensor(1 / .07))
        if config["structured"]:
            self.pres = nn.Linear(256, len(config["entities"]) * 4)
            self.cnt = nn.Linear(256, 8)
        for name, size, repeats in (("xy", 14, 5), ("xy2", 28, 1)):
            axis = torch.linspace(-1, 1, size)
            grid = torch.stack(torch.meshgrid(axis, axis, indexing="ij"), -1)
            self.register_buffer(name, grid.reshape(-1, 2).repeat(repeats, 1))
        self.register_buffer("offset", torch.arange(5).repeat_interleave(196))

    def forward(self, patches, questions, valid):
        if patches.shape[1:] != (5, 196, 1024) or not valid.any(1).all():
            raise ValueError("Expected five patch grids with at least one valid frame")
        v = self.p(patches.flatten(1, 2).float()) + self.pos(self.xy) + self.off(self.offset)
        context, _ = self.window_att(self.q(questions)[:, None], v, v,
                                     key_padding_mask=~valid.repeat_interleave(196, 1),
                                     need_weights=False)
        h = self.hidden(torch.cat([questions, context[:, 0]], 1))
        similarity = F.normalize(self.ans_proj(h)) @ F.normalize(self.ans_emb).T
        logits = self.general(h) + .2 * (similarity * self.ans_scale.clamp(0, 100))
        out = {"general": logits}
        if hasattr(self, "pres"):
            out.update(presence=self.pres(h).reshape(len(h), -1, 4), count=self.cnt(h))
        return out


def decode(config, out, questions):
    result = [config["answers"][i] for i in out["general"].argmax(1).tolist()]
    if "presence" in out:
        for i, text in enumerate(questions):
            q = " ".join(text.casefold().split())
            if q in ("which anatomical structures are present?", "which tools are present?"):
                presence = out["presence"][i].sigmoid()
                counts = (presence > .5).sum(1)
                if not counts.sum():
                    counts[presence[:, 0].argmax()] = 1
                result[i] = ", ".join(e for e, n in zip(config["entities"], counts.tolist())
                                      for _ in range(n))
            elif re.search(r"\b(?:how many|what number(?: of)?|number of)\b", q):
                result[i] = str(int((out["count"][i].sigmoid() > .5).sum()))
    return result


def load_head(folder):
    folder = Path(folder)
    config = json.loads((folder / "config.json").read_text())
    raw = (folder / "model.safetensors").read_bytes()
    if hashlib.sha256(raw).hexdigest() != config["sha256"]:
        raise ValueError("Weights checksum mismatch")
    cls = {"patch": PatchAttention, "window": WindowAttention}[config["architecture"]]
    model = cls(config)
    model.load_state_dict(load(raw), strict=True)
    return model.eval(), config
