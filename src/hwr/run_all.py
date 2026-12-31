"""Evaluate the trained models and write reports/results.json and the figures.

    PYTHONPATH=src python -m hwr.train random && PYTHONPATH=src python -m hwr.train by_form
    PYTHONPATH=src python -m hwr.run_all
"""
from __future__ import annotations

import json
from collections import Counter

import numpy as np
import torch

from . import data as D
from . import figures as F
from .config import ROOT, load_config, load_targets
from .metrics import Lexicon, edit_distance, score
from .model import CRNN
from .train import Vocab, predict, split_arrays


def profile(cfg, sp) -> dict:
    raw = [l for l in (ROOT / cfg["data"]["words_file"]).read_text(encoding="utf-8").splitlines() if not l.startswith("#")]
    status = Counter(l.split(" ")[1] for l in raw)
    _, _, bad = D.load_cache(cfg)
    tr = sp["train"][1]
    te = sp["test"][1]
    lens = np.array([len(l) for l in tr])
    words = Counter(tr)
    top = words.most_common(10)
    train_set = set(tr)
    return {
        "n_lines": len(raw), "n_ok": status["ok"], "n_err": status["err"], "n_unreadable": len(bad),
        "unreadable": bad, "split_sizes": {k: len(v[1]) for k, v in sp.items()},
        "n_chars": len(Vocab(tr).chars), "max_len": int(lens.max()), "mean_len": float(lens.mean()),
        "share_len_le3": float(np.mean(lens <= 3)), "n_distinct_train_words": len(words),
        "top_words": [{"word": w, "count": c, "share": c / len(tr)} for w, c in top],
        "test_oov_share": float(np.mean([w not in train_set for w in te])),
        "test_chars_not_in_train": sorted({c for w in te for c in w} - set(Vocab(tr).chars)),
    }


def evaluate(cfg, kind: str) -> dict:
    images, sp = split_arrays(cfg, kind)
    vocab = Vocab(sp["train"][1])
    lex = Lexicon(sp["train"][1])
    te_idx, te_lab, te_ids = sp["test"]
    hist = json.loads((ROOT / f"reports/history_{kind}.json").read_text(encoding="utf-8"))
    out = {"profile": profile(cfg, sp), "history": hist,
           "best_epoch": int(min(hist, key=lambda h: h["val_cer"])["epoch"])}
    base = Counter(sp["train"][1]).most_common(1)[0][0]
    out["baseline"] = score(te_lab, [base] * len(te_lab)) | {"word": base}
    preds = {}
    for ck in (f"epoch{cfg['training']['submitted_epochs']}", "best"):
        m = CRNN(vocab.n_classes, cfg["data"]["height"], cfg["data"]["width"], cfg["model"])
        m.load_state_dict(torch.load(ROOT / f"reports/model_{kind}_{ck}.pt", weights_only=True))
        g = predict(m, vocab, images, te_idx)
        lx = [lex.decode(p) for p in g]
        preds[ck] = g
        out[ck] = {"greedy": score(te_lab, g), "lexicon": score(te_lab, lx)}
    best = preds["best"]
    out["_dist"] = np.array([edit_distance(t, p) for t, p in zip(te_lab, best)])
    out["_len"] = np.array([len(t) for t in te_lab])
    by_len = {}
    for lo, hi, name in ((1, 1, "1"), (2, 3, "2-3"), (4, 6, "4-6"), (7, 9, "7-9"), (10, 99, "10+")):
        sel = [i for i, t in enumerate(te_lab) if lo <= len(t) <= hi]
        by_len[name] = score([te_lab[i] for i in sel], [best[i] for i in sel])
    out["by_length"] = by_len
    oov = [i for i, t in enumerate(te_lab) if t not in lex.set]
    out["oov"] = {"n": len(oov), "greedy": score([te_lab[i] for i in oov], [best[i] for i in oov])}
    rng = np.random.default_rng(cfg["training"]["seed"])
    pick = rng.choice(len(te_lab), 16, replace=False)
    out["examples"] = [{"id": te_ids[i], "truth": te_lab[i], "pred": best[i]} for i in pick]
    out["_example_images"] = images[te_idx[pick]]
    return out


def main() -> None:
    cfg = load_config()
    tg = load_targets()
    res = {"random": evaluate(cfg, "random"), "by_form": evaluate(cfg, "by_form")}
    ex_img = res["random"].pop("_example_images")
    res["by_form"].pop("_example_images")
    r, f = res["random"], res["by_form"]
    # Added after the results: the two test sets differ, so put a bootstrap interval on the CER gap (c4).
    bs = cfg["added_after_results"]["bootstrap"]
    rng = np.random.default_rng(bs["seed"])
    def boot_cer(x):
        d, n = x.pop("_dist"), x.pop("_len")
        idx = rng.integers(0, len(d), size=(bs["draws"], len(d)))
        return d[idx].sum(1) / n[idx].sum(1)
    gap = boot_cer(f) - boot_cer(r)
    res["form_gap_boot"] = {"lo": float(np.quantile(gap, 0.025)), "hi": float(np.quantile(gap, 0.975)),
                            "share_le_0": float(np.mean(gap <= 0)), "draws": int(bs["draws"])}
    sub = f"epoch{cfg['training']['submitted_epochs']}"
    cl = {
        "c1": r["best"]["greedy"]["cer"] < r[sub]["greedy"]["cer"],
        "c2": r["best"]["greedy"]["cer"] <= 0.15,
        "c3": r["best"]["lexicon"]["word_accuracy"] - r["best"]["greedy"]["word_accuracy"] >= 0.02,
        "c4": f["best"]["greedy"]["cer"] > r["best"]["greedy"]["cer"],
        "c5": min(r[sub]["greedy"]["word_accuracy"], r["best"]["greedy"]["word_accuracy"])
              - r["baseline"]["word_accuracy"] > 0.30,
    }
    res["claims"] = {k: {"text": cfg["claims"][k]["text"], "blind": cfg["claims"][k]["blind"], "holds": bool(v)}
                     for k, v in cl.items()}

    def row(name, s):
        return {"Model": name, "Test CER": f"{s['cer']:.3f}", "Word accuracy": f"{s['word_accuracy']:.1%}",
                "Mean edit distance": f"{s['mean_edit_distance']:.2f}"}
    res["tables"] = {
        "results": {"columns": ["Model", "Test CER", "Word accuracy", "Mean edit distance"], "rows": [
            row(f"Most frequent word (\"{r['baseline']['word']}\")", r["baseline"]),
            row(f"CRNN, {cfg['training']['submitted_epochs']} epochs (as submitted)", r[sub]["greedy"]),
            row(f"CRNN, best of {cfg['training']['epochs']} epochs (epoch {r['best_epoch']})", r["best"]["greedy"]),
            row("Best CRNN + lexicon decoding", r["best"]["lexicon"]),
            row(f"Best CRNN, by-form split (epoch {f['best_epoch']})", f["best"]["greedy"]),
            row("Best CRNN, by-form split + lexicon", f["best"]["lexicon"])]},
        "by_length": {"columns": ["Word length", "Test words", "CER", "Word accuracy"], "rows": [
            {"Word length": k, "Test words": f"{v['n']:,}", "CER": f"{v['cer']:.3f}",
             "Word accuracy": f"{v['word_accuracy']:.1%}"} for k, v in r["by_length"].items()]},
        "claims": {"columns": ["Claim", "Statement", "Blind", "Result"], "rows": [
            {"Claim": k, "Statement": v["text"], "Blind": "yes" if v["blind"] else "no",
             "Result": "holds" if v["holds"] else "fails"} for k, v in res["claims"].items()]},
    }
    res["prose"] = {
        "n_claims": len(cl), "n_hold": sum(cl.values()),
        "cer_gain_vs_submitted": r[sub]["greedy"]["cer"] - r["best"]["greedy"]["cer"],
        "lexicon_gain_pts": 100 * (r["best"]["lexicon"]["word_accuracy"] - r["best"]["greedy"]["word_accuracy"]),
        "form_gap_cer": f["best"]["greedy"]["cer"] - r["best"]["greedy"]["cer"],
        "baseline_gap_pts": 100 * (r["best"]["greedy"]["word_accuracy"] - r["baseline"]["word_accuracy"]),
        # median, not mean: one random-split epoch stalled for about 9 hours
        "minutes_per_epoch": float(np.median([h["seconds"] for h in r["history"] + f["history"]]) / 60),
        "longest_epoch_hours": float(max(h["seconds"] for h in r["history"]) / 3600),
        "submitted_gap_form_minus_random_epoch10": f[sub]["greedy"]["cer"] - r[sub]["greedy"]["cer"],
    }
    res["targets_used"] = tg["submitted"]
    res["figures"] = F.make_all(res, ex_img, cfg)
    (ROOT / "reports" / "results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8",
                                                   newline="\n")
    print(json.dumps({k: v["holds"] for k, v in res["claims"].items()}))


if __name__ == "__main__":
    main()
