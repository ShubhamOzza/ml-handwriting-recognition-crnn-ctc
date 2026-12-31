"""The project figures, written to figures/ and docs/figures/."""
from __future__ import annotations

import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from . import vizstyle as V  # noqa: E402
from .config import ROOT  # noqa: E402


def _save(fig, name: str) -> str:
    p = ROOT / "figures" / name
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p)
    plt.close(fig)
    (ROOT / "docs" / "figures").mkdir(parents=True, exist_ok=True)
    shutil.copy(p, ROOT / "docs" / "figures" / name)
    return f"figures/{name}"


def curves(res: dict, cfg: dict) -> str:
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.6))
    for i, (kind, lab) in enumerate((("random", "random split (as submitted)"), ("by_form", "by-form split"))):
        h = res[kind]["history"]
        e = [x["epoch"] for x in h]
        ax[0].plot(e, [x["train_loss"] for x in h], color=V.SERIES[i], label=lab)
        ax[1].plot(e, [x["val_cer"] for x in h], color=V.SERIES[i], label=lab)
    for a in ax:
        a.axvline(cfg["training"]["submitted_epochs"], color=V.NEUTRAL, lw=1, ls="--")
        a.set_xlabel("epoch")
        a.legend()
    ax[0].set_ylabel("training CTC loss")
    ax[1].set_ylabel("validation CER")
    ax[0].set_title("Training loss")
    ax[1].set_title("Validation CER (dashed line: epoch submitted)")
    return _save(fig, "fig2_training_curves.png")


def by_length(res: dict) -> str:
    bl = res["random"]["by_length"]
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    ks = list(bl)
    ax.bar(ks, [bl[k]["word_accuracy"] * 100 for k in ks], color=V.SERIES[0], width=0.6, zorder=2)
    for i, k in enumerate(ks):
        ax.text(i, bl[k]["word_accuracy"] * 100 + 1.5, f"{bl[k]['word_accuracy']:.0%}", ha="center", color=V.INK, fontsize=8.5)
    ax.set_xlabel("letters in the word")
    ax.set_ylabel("test word accuracy, %")
    ax.set_ylim(0, 105)
    ax.grid(axis="x", visible=False)
    ax.set_title("Best model, random split: short words are read far more often")
    return _save(fig, "fig3_accuracy_by_length.png")


def examples(res: dict, imgs: np.ndarray) -> str:
    ex = res["random"]["examples"]
    fig, axs = plt.subplots(4, 4, figsize=(11, 4.6))
    for a, e, im in zip(axs.ravel(), ex, imgs):
        a.imshow(im, cmap="gray", vmin=0, vmax=255)
        ok = e["truth"] == e["pred"]
        a.set_title(f"{e['truth']}  ->  {e['pred'] or '(empty)'}", fontsize=8.5, color=V.INK if ok else V.CRITICAL)
        a.axis("off")
    fig.suptitle("Sixteen random test words: truth -> prediction (red: wrong), as the model sees them", fontsize=10.5)
    return _save(fig, "fig1_test_predictions.png")


def make_all(res: dict, imgs: np.ndarray, cfg: dict) -> dict:
    V.apply()
    return {"examples": examples(res, imgs), "curves": curves(res, cfg), "by_length": by_length(res)}
