"""Train the CRNN on one split and keep the epoch-10 and best-validation weights.

    PYTHONPATH=src python -m hwr.train random      # or by_form
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import torch
from torch import nn

from . import data as D
from .config import ROOT, load_config
from .metrics import score
from .model import CRNN


class Vocab:
    def __init__(self, train_labels: list[str]):
        self.chars = sorted({c for l in train_labels for c in l})
        self.index = {c: i + 1 for i, c in enumerate(self.chars)}   # 0 is the CTC blank
        self.max_len = max(len(l) for l in train_labels)

    @property
    def n_classes(self) -> int:
        return len(self.chars) + 1

    def encode(self, s: str) -> list[int]:
        return [self.index[c] for c in s if c in self.index]

    def greedy(self, logp: torch.Tensor) -> list[str]:
        """logp (time, batch, classes) -> strings: best class per step, merge repeats, drop blanks."""
        best = logp.argmax(-1).T.cpu().numpy()
        out = []
        for row in best:
            s, prev = [], 0
            for k in row:
                if k != prev and k != 0:
                    s.append(self.chars[k - 1])
                prev = k
            out.append("".join(s[: self.max_len]))
        return out


def split_arrays(cfg: dict, kind: str):
    images, ids, _ = D.load_cache(cfg)
    pos = {w: i for i, w in enumerate(ids)}
    lines = D.read_lines(cfg)
    parts = (D.random_split if kind == "random" else D.form_split)(lines, cfg["splits"][kind])
    out = {}
    for name, ls in parts.items():
        ls = [l for l in ls if D.word_id(l) in pos]
        out[name] = (np.array([pos[D.word_id(l)] for l in ls]), [D.label(l) for l in ls], [D.word_id(l) for l in ls])
    return images, out


def batches(images, idx, bs, order=None):
    order = np.arange(len(idx)) if order is None else order
    for s in range(0, len(order), bs):
        sel = idx[order[s:s + bs]]
        yield order[s:s + bs], torch.from_numpy(images[sel].astype(np.float32) / 255.0).unsqueeze(1)


@torch.no_grad()
def predict(model, vocab, images, idx, bs=256):
    model.eval()
    out = []
    for _, x in batches(images, idx, bs):
        out += vocab.greedy(model(x))
    return out


def train(kind: str) -> None:
    cfg = load_config()
    t = cfg["training"]
    torch.manual_seed(t["seed"])
    torch.set_num_threads(t["threads"])
    rng = np.random.default_rng(t["seed"])
    images, sp = split_arrays(cfg, kind)
    tr_idx, tr_lab, _ = sp["train"]
    va_idx, va_lab, _ = sp["validation"]
    vocab = Vocab(tr_lab)
    model = CRNN(vocab.n_classes, cfg["data"]["height"], cfg["data"]["width"], cfg["model"])
    opt = torch.optim.Adam(model.parameters(), lr=t["learning_rate"])
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    enc = [vocab.encode(l) for l in tr_lab]
    steps = cfg["data"]["width"] // 4
    hist, best = [], np.inf
    tag = f"reports/model_{kind}"
    for ep in range(1, t["epochs"] + 1):
        model.train()
        t0, tot, nb = time.time(), 0.0, 0
        for pos, x in batches(images, tr_idx, t["batch_size"], rng.permutation(len(tr_idx))):
            ys = [enc[i] for i in pos]
            y = torch.tensor([c for s in ys for c in s], dtype=torch.long)
            yl = torch.tensor([len(s) for s in ys], dtype=torch.long)
            loss = ctc(model(x), y, torch.full((len(ys),), steps, dtype=torch.long), yl)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot, nb = tot + float(loss), nb + 1
        va = score(va_lab, predict(model, vocab, images, va_idx))
        hist.append({"epoch": ep, "train_loss": tot / nb, "val_cer": va["cer"], "val_word_accuracy": va["word_accuracy"],
                     "seconds": time.time() - t0})
        print(json.dumps(hist[-1]), flush=True)
        if ep == t["submitted_epochs"]:
            torch.save(model.state_dict(), ROOT / f"{tag}_epoch{ep}.pt")
        if va["cer"] < best:
            best = va["cer"]
            torch.save(model.state_dict(), ROOT / f"{tag}_best.pt")
        (ROOT / f"reports/history_{kind}.json").write_text(json.dumps(hist, indent=1), encoding="utf-8")


if __name__ == "__main__":
    train(sys.argv[1])
