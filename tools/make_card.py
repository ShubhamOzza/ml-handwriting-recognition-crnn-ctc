"""Write reports/card.json, the portfolio card, from results.json. The thumbnail draws validation CER by epoch for
both splits from the training histories, so the card carries no typed number.

    python tools/make_card.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from render import load_context, render_text  # noqa: E402

DESC = ("The Keras CRNN-CTC handwriting example I submitted after {{targets.submitted.epochs}} epochs, rebuilt in "
        "PyTorch and measured on IAM words: {{results.random.epoch10.greedy.word_accuracy:.0%}} of test words right "
        "as submitted, {{results.random.best.greedy.word_accuracy:.0%}} trained to epoch {{results.random.best_epoch}}, "
        "{{results.random.best.lexicon.word_accuracy:.0%}} with a lexicon.")


def thumb(res: dict) -> str:
    lines = []
    for kind, col in (("by_form", "#9c9c9c"), ("random", "#257de0")):
        v = [h["val_cer"] for h in res[kind]["history"]]
        pts = " ".join(f"{20 + 280 * i / (len(v) - 1):.1f},{146 - 112 * (1 - x):.1f}" for i, x in enumerate(v))
        lines.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2.5"/>')
    return ('<svg viewBox="0 0 320 160" preserveAspectRatio="none">'
            '<text x="160" y="16" font-family="IBM Plex Mono,monospace" font-size="8.5" fill="rgba(20,30,20,.45)" '
            'text-anchor="middle">VALIDATION CER BY EPOCH, RANDOM (BLUE) AND BY-PAGE SPLIT</text>' + "".join(lines) + "</svg>")


if __name__ == "__main__":
    ctx = load_context(ROOT)
    card = {"tag": "Course project",
            "title": "Reading Handwritten Words with a CRNN and CTC",
            "desc": render_text(DESC, ctx),
            "stack": ["Python", "PyTorch", "CRNN", "CTC loss", "Computer vision"],
            "page": "projects/ml-handwriting-recognition-crnn-ctc.html",
            "thumb": thumb(ctx["results"])}
    out = ROOT / "reports" / "card.json"
    out.write_text(json.dumps(card, indent=1, ensure_ascii=False), encoding="utf-8")
    print(out.relative_to(ROOT))
