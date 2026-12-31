import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from hwr import data as D
from hwr.config import load_config
from hwr.metrics import Lexicon, edit_distance, score
from hwr.model import CRNN
from hwr.train import Vocab

ROOT = Path(__file__).resolve().parents[1]
HAS_DATA = (ROOT / "data" / "words.txt").exists()


def test_edit_distance():
    assert edit_distance("kitten", "sitting") == 3
    assert edit_distance("", "abc") == 3
    assert edit_distance("same", "same") == 0


def test_score_cer_is_total_edits_over_total_chars():
    s = score(["abcd", "ef"], ["abcd", "e"])
    assert s["cer"] == pytest.approx(1 / 6)
    assert s["word_accuracy"] == 0.5


def test_lexicon_snaps_to_nearest_and_prefers_frequent_words():
    lex = Lexicon(["the", "the", "she", "house"])
    assert lex.decode("tho") == "the"          # one edit from both "the" and "she"; "the" is more frequent
    assert lex.decode("hause") == "house"
    assert lex.decode("house") == "house"


def test_resize_pad_keeps_aspect_and_pads_with_zeros():
    img = Image.fromarray(np.full((10, 80), 255, dtype=np.uint8))   # 80 wide, 10 high
    out = D.resize_pad(img, 128, 32)
    assert out.shape == (32, 128)
    cols = np.where(out.max(0) > 0)[0]
    rows = np.where(out.max(1) > 0)[0]
    assert len(cols) == 128 and len(rows) == 16                       # 80x10 scales by 1.6 to 128x16
    assert out[0].max() == 0 and out[-1].max() == 0


def test_greedy_merges_repeats_and_drops_blanks():
    v = Vocab(["ab", "abba"])                                         # longest training word sets the cap
    seq = [1, 1, 0, 1, 2, 2, 0]                                       # a a - a b b -  ->  "aab"
    logp = torch.full((len(seq), 1, v.n_classes), -10.0)
    for t, k in enumerate(seq):
        logp[t, 0, k] = 0.0
    assert v.greedy(logp) == ["aab"]


def test_model_output_shape():
    m = CRNN(79)
    out = m(torch.rand(2, 1, 32, 128))
    assert out.shape == (32, 2, 79)
    assert torch.allclose(out.exp().sum(-1), torch.ones(32, 2), atol=1e-5)


@pytest.mark.skipif(not HAS_DATA, reason="IAM data not downloaded")
def test_splits_match_the_example_and_forms_do_not_overlap():
    cfg = load_config()
    lines = D.read_lines(cfg)
    r = D.random_split(lines, cfg["splits"]["random"])
    assert sum(len(v) for v in r.values()) == len(lines)
    assert len(r["validation"]) == len(r["test"])
    f = D.form_split(lines, cfg["splits"]["by_form"])
    forms = {k: {"-".join(D.word_id(l).split("-")[:2]) for l in v} for k, v in f.items()}
    assert not (forms["train"] & forms["test"]) and not (forms["train"] & forms["validation"])


@pytest.mark.skipif(not (ROOT / "reports" / "results.json").exists(), reason="run_all not run yet")
def test_documents_are_current():
    for tool in ("render.py", "make_notebook.py"):
        out = subprocess.run([sys.executable, str(ROOT / "tools" / tool), "--check"], capture_output=True, text=True)
        assert out.returncode == 0, out.stdout + out.stderr
