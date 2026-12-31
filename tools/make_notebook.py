"""Write notebooks/Handwriting_Recognition_CRNN_CTC.ipynb (executed afterwards with nbconvert).

The notebook reloads reports/results.json and, when the IAM images are on disk, re-scores the saved best model on
the test split and checks the numbers match. Prose numbers are {{tokens}} rendered by tools/render.py.

    python tools/make_notebook.py           write the notebook
    python tools/make_notebook.py --check   exit 1 if the notebook's text is out of date (used by the tests)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from render import load_context, render_text  # noqa: E402

OUT = ROOT / "notebooks" / "Handwriting_Recognition_CRNN_CTC.ipynb"

CELLS = [
("md", """# How well does a small CRNN read handwritten words, and what did my 10-epoch submission actually achieve?

For the Hands-on Project in Fundamentals of Machine Learning (UT Dallas, Fall 2025) I submitted the Keras example
"Handwriting recognition" by A. K. Nain and Sayak Paul, run with {{targets.submitted.epochs}} epochs and saved
without outputs, and two slide decks. Neither the notebook nor the decks report a single result, and one deck says
the model trained for 50+ epochs. This notebook rebuilds the model in PyTorch, trains it for
{{config.training.epochs}} epochs on two splits and measures what it reads.

The 10-epoch model I submitted gets {{results.random.epoch10.greedy.word_accuracy:.1%}} of test words exactly right,
with a character error rate (CER) of {{results.random.epoch10.greedy.cer:.3f}}. Trained to epoch
{{results.random.best_epoch}}, the same network reads {{results.random.best.greedy.word_accuracy:.1%}} (CER
{{results.random.best.greedy.cer:.3f}}), and snapping each prediction to the nearest training word lifts that to
{{results.random.best.lexicon.word_accuracy:.1%}}.

Main results.

* {{results.random.profile.split_sizes.test:,}} test words from the IAM database. Always guessing the most common
  word, "{{results.random.baseline.word}}", gets {{results.random.baseline.word_accuracy:.1%}}.
* The best model gets one-letter and two-to-three-letter words right {{results.random.by_length.1.word_accuracy:.0%}}
  and {{results.random.by_length.2-3.word_accuracy:.0%}} of the time, but words of ten letters or more only
  {{results.random.by_length.10+.word_accuracy:.0%}}.
* Keeping every handwritten page on one side of the split changes the CER by {{results.prose.form_gap_cer:+.3f}}, with a
  bootstrap interval from {{results.form_gap_boot.lo:+.3f}} to {{results.form_gap_boot.hi:+.3f}}.
* All {{results.prose.n_claims}} claims I wrote down before training hold, though c4 only by that small gap."""),

("md", """## 0. Setup

The code is in `src/hwr`: `data.py` reads and resizes the images, `model.py` is the network, `train.py` trains it
and saves the weights after epoch {{config.training.submitted_epochs}} and at the best validation CER, `metrics.py`
has edit distance, CER and the lexicon decoder, and `run_all.py` writes `reports/results.json`. The IAM images and
the weights are not committed, so the re-scoring cell runs only when they are on disk."""),

("code", """import json, sys
from pathlib import Path

import numpy as np
import pandas as pd
from IPython.display import Image, display

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
from hwr.config import load_config

cfg = load_config()
res = json.loads((ROOT / "reports" / "results.json").read_text(encoding="utf-8"))
pd.set_option("display.max_colwidth", 120)

def tab(name):
    t = res["tables"][name]
    return pd.DataFrame(t["rows"], columns=t["columns"])

def fig(name):
    display(Image(str(ROOT / res["figures"][name])))

HAVE_DATA = (ROOT / cfg["data"]["cache"]).exists() and (ROOT / "reports" / "model_random_best.pt").exists()
print("images and weights on disk:", HAVE_DATA)"""),

("md", """## 1. The brief, and where I left off

The project asked for a hands-on machine learning build presented in class. I chose the Keras handwriting example,
which reads one handwritten word from an image with a convolutional recurrent network (CRNN) trained with CTC loss.
What I handed in:

* the example's notebook with `epochs = {{targets.submitted.epochs}}`, saved without outputs, so it shows no
  prediction, loss or error rate;
* a deck that says the model "trained for 50+ epochs", and a second deck whose results slide still holds the
  placeholder "[Insert screenshot of notebook prediction here]";
* a slide saying the resize pads the image with white pixels. The example pads with zeros, which is black (the
  black bars in the figure in section 6).

So there is no submitted number to check. This rebuild produces the first one, and measures the model I submitted by
keeping its weights after epoch {{config.training.submitted_epochs}}."""),

("md", """| | Submission | This rebuild | Why |
|---|---|---|---|
| Framework | Keras / TensorFlow | PyTorch, same layers; LSTM dropout applied between layers, not inside them | the project venv has no TensorFlow |
| Data and split | IAM words marked "ok", shuffled with seed 42, 90 / 5 / 5 | the same, plus a split by handwritten page | the random split puts words from one page on both sides |
| Training | {{targets.submitted.epochs}} epochs | {{config.training.epochs}} epochs, weights kept at epoch {{config.training.submitted_epochs}} and at the best validation CER | measures the submitted model and the trained one with the same code |
| Decoding | greedy CTC | greedy, plus a lexicon of training words | the decks list better decoding as future work |
| Evaluation | edit distance on validation, printed during training | CER, word accuracy and mean edit distance on the test split, against a baseline | a number someone can compare |"""),

("md", """## 2. The data

IAM's `words.txt` lists every word image with its transcription and a segmentation status. I keep the
{{results.random.profile.n_ok:,}} of {{results.random.profile.n_lines:,}} lines marked "ok", as the example does, and
skip {{results.random.profile.n_unreadable}} images that cannot be opened."""),

("code", """p = res["random"]["profile"]
print("split sizes:", p["split_sizes"])
print("characters:", p["n_chars"], "| longest word:", p["max_len"], "| mean length:", round(p["mean_len"], 2))
print("distinct training words:", p["n_distinct_train_words"], "| test words never seen in training:", f"{p['test_oov_share']:.1%}")
pd.DataFrame(p["top_words"]).assign(share=lambda d: d.share.map("{:.1%}".format))"""),

("md", """The labels are short. The mean word has {{results.random.profile.mean_len:.1f}} characters and
{{results.random.profile.share_len_le3:.0%}} have three or fewer, because IAM counts punctuation marks as words: the
second and third most common "words" are a comma and a full stop. {{results.random.profile.test_oov_share:.1%}} of test
words never appear in training. No test character is missing from the training vocabulary of
{{results.random.profile.n_chars}} characters."""),

("md", """## 3. Preprocessing and model

Each image is resized to fit 32 x 128 pixels without stretching and padded with zeros, then scaled to [0, 1]. The
network, the example's, is in the design table below. The two pooling layers turn the 128-pixel width into 32 time
steps, and at each step the output layer gives a probability for each character plus a CTC blank. CTC loss (Graves
et al., 2006) sums over every way of placing the word's letters on those 32 steps, so the model never needs to know
where each letter sits. This is the pattern of Shi, Bai and Yao's CRNN, and the course's week 6 slides cover the two
parts: convolution and pooling layers for images, recurrent layers for sequences (Géron, 2019, chapters 14 and 15,
goes into more depth)."""),

("md", """| Choice | Setting | Why |
|---|---|---|
| Input | 32 x 128, aspect ratio kept, zero padding | the example's distortion-free resize |
| Convolution | {{config.model.conv_filters}} filters, 3 x 3, ReLU, each followed by 2 x 2 max pooling | reads strokes; the width becomes 32 time steps |
| Dense | {{config.model.dense_units}} units, dropout {{config.model.dense_dropout}} | shrinks each column of features |
| Recurrent | bidirectional LSTMs of {{config.model.lstm_units}} units, dropout {{config.model.lstm_dropout}} | reads the sequence both ways, so a letter's neighbours help |
| Loss | CTC, blank = class 0 | no letter positions needed |
| Optimizer | Adam, learning rate {{config.training.learning_rate}}, batch {{config.training.batch_size}} | the example's settings |
| Epochs | {{config.training.epochs}}, keep the lowest validation CER | the example's comment says good results need about 50 |
| Decoding | greedy: best class each step, merge repeats, drop blanks | the example's decoder |
| Lexicon | replace the greedy word by the nearest training word by edit distance, ties to the more common word | an addition |
| Baseline | the most common training word for every image | the floor any reader must beat |
| Second split | by form (handwritten page), 90 / 5 / 5, seed {{config.splits.by_form.seed}} | checks whether sharing a page across splits flatters the score |"""),

("md", """## 4. Training

Each model trained for {{config.training.epochs}} epochs on CPU, at a median of {{results.prose.minutes_per_epoch:.1f}}
minutes an epoch. One epoch of the random-split run took {{results.prose.longest_epoch_hours:.1f}} hours because the
process stalled; its loss and validation CER are in line with the epochs on either side, so only the time changed."""),

("code", """fig("curves")"""),

("md", """The training loss falls steadily on both splits. Validation CER drops fast until about epoch 20 and slowly after
that. At epoch {{config.training.submitted_epochs}}, where my submission stopped, it is still falling quickly, so the
submitted model was undertrained. The lowest validation CER comes at epoch {{results.random.best_epoch}} on the random
split and {{results.by_form.best_epoch}} on the by-form split."""),

("md", """## 5. Results on the test split"""),

("code", """tab("results")"""),

("md", """The submitted model's CER is {{results.random.epoch10.greedy.cer:.3f}} and the trained model's
{{results.random.best.greedy.cer:.3f}}, a fall of {{results.prose.cer_gain_vs_submitted:.3f}}, so claim c1 holds; c2 (CER
at or below 0.15) holds too. The best model gets {{results.prose.baseline_gap_pts:.0f}} points more words right than the
baseline, and even the submitted model beats it by far more than 30 points (c5).

Lexicon decoding raises word accuracy by {{results.prose.lexicon_gain_pts:.1f}} points (c3) but makes the CER slightly
worse, {{results.random.best.lexicon.cer:.3f}} against {{results.random.best.greedy.cer:.3f}}. A greedy reading that is
one letter off often snaps to the right word, but when it snaps to the wrong one, several letters change. The
lexicon can never produce a word missing from training: on the {{results.random.oov.n}} such test words the greedy
reader is right {{results.random.oov.greedy.word_accuracy:.0%}} of the time, and the lexicon would be right on none."""),

("code", """if HAVE_DATA:
    import torch
    from hwr.metrics import Lexicon, score
    from hwr.model import CRNN
    from hwr.train import Vocab, predict, split_arrays
    images, sp = split_arrays(cfg, "random")
    vocab = Vocab(sp["train"][1])
    m = CRNN(vocab.n_classes, cfg["data"]["height"], cfg["data"]["width"], cfg["model"])
    m.load_state_dict(torch.load(ROOT / "reports" / "model_random_best.pt", weights_only=True))
    g = predict(m, vocab, images, sp["test"][0])
    s = score(sp["test"][1], g)
    assert np.isclose(s["cer"], res["random"]["best"]["greedy"]["cer"])
    assert np.isclose(s["word_accuracy"], res["random"]["best"]["greedy"]["word_accuracy"])
    print(f"re-scored: CER {s['cer']:.4f}, word accuracy {s['word_accuracy']:.4f} (matches results.json)")"""),

("md", """## 6. What the model gets wrong"""),

("code", """fig("examples")"""),

("md", """Sixteen test words drawn at random. The model reads the short common words and makes letter-level slips on
longer ones: "mountains" becomes "monntsins" and "homicidal" becomes "homocidal", each close enough for a lexicon to
fix. The black bars are the zero padding."""),

("code", """tab("by_length")"""),

("code", """fig("by_length")"""),

("md", """Word accuracy falls with length, from {{results.random.by_length.1.word_accuracy:.0%}} for one-character words to
{{results.random.by_length.10+.word_accuracy:.0%}} for ten or more, while CER rises from
{{results.random.by_length.1.cer:.3f}} to {{results.random.by_length.10+.cer:.3f}}. A long word has more letters to get
wrong, and every one must be right for the word to count."""),

("md", """## 7. Does sharing a page across splits flatter the score?

In the random split, words from the same handwritten page land in training and in test, so the model may have seen
that hand already. The by-form split keeps each page on one side. I expected a clearly higher CER (claim c4)."""),

("md", """The by-form test CER is {{results.by_form.best.greedy.cer:.3f}} against {{results.random.best.greedy.cer:.3f}},
higher by {{results.prose.form_gap_cer:.3f}}, so c4 holds as written. But the two test sets are different words. A
bootstrap of {{results.form_gap_boot.draws:,}} draws, resampling the words of each test set, puts the gap between
{{results.form_gap_boot.lo:+.3f}} and {{results.form_gap_boot.hi:+.3f}}; in {{results.form_gap_boot.share_le_0:.0%}} of
draws it is zero or below. At epoch {{config.training.submitted_epochs}} the by-form model is even better, by
{{results.prose.submitted_gap_form_minus_random_epoch10:+.3f}}. So I cannot tell the two splits apart. One reason may be
that IAM has more pages than writers (Marti and Bunke, 2002), so the same writer can still appear on both sides of
the by-form split. I added the bootstrap after seeing the gap."""),

("md", """## 8. The claims

All five were written into `config.yaml` and committed before any training run."""),

("code", """tab("claims")"""),

("md", """## 9. Re-evaluation

What holds. The example's network learns to read IAM words well on a laptop CPU: a CER of
{{results.random.best.greedy.cer:.3f}} after {{results.random.best_epoch}} epochs, and
{{results.random.best.lexicon.word_accuracy:.0%}} of words exactly right with a lexicon. The lexicon helps word
accuracy, as the decks' future-work slide hoped better decoding would.

What does not. The deck's "50+ epochs": the notebook I submitted ran {{targets.submitted.epochs}}, and its model is
much weaker, with a CER of {{results.random.epoch10.greedy.cer:.3f}}. The deck's white padding: it is black. And the
expectation behind c4, that the random split flatters the model, is not supported; the gap is inside the noise.

What I got wrong. I presented a model without ever measuring it. I described training I did not run. I also wrote c4
as "higher CER" with no margin or interval, so it holds on a gap too small to mean anything."""),

("md", """| What I proposed or expected | What happened |
|---|---|
| c1, the trained model beats the submitted one | holds, CER {{results.random.epoch10.greedy.cer:.3f}} to {{results.random.best.greedy.cer:.3f}} |
| c2, CER at or below 0.15 | holds ({{results.random.best.greedy.cer:.3f}}) |
| c3, lexicon adds 2 points of word accuracy | holds (+{{results.prose.lexicon_gain_pts:.1f}}), but CER gets slightly worse |
| c4, by-form CER is higher | holds by {{results.prose.form_gap_cer:.3f}}, interval spans zero |
| c5, both models beat the baseline by 30 points | holds |
| about three minutes an epoch | median {{results.prose.minutes_per_epoch:.1f}} |"""),

("md", """Changes after pre-registration. The bootstrap interval on the c4 gap and the median epoch time (the mean was
distorted by the stalled epoch) were added after the results; `config.yaml` marks the bootstrap block as added.

What I would do next. Split by writer, using the form-to-writer table in the full IAM download, to give c4 a fair test. Augment the images
(slant, blur, stroke width), which the second deck lists as future work. Try beam search with a word-level language
model in place of the nearest-word lexicon, so that unseen words are not forced into known ones."""),

("md", """## 10. Wrap up

How well does a small CRNN read handwritten words? On IAM, trained for {{results.random.best_epoch}} epochs, it gets
{{results.random.best.greedy.word_accuracy:.0%}} of test words exactly right and {{results.random.best.lexicon.word_accuracy:.0%}}
with a lexicon of training words, at a character error rate of {{results.random.best.greedy.cer:.3f}}. The
{{targets.submitted.epochs}}-epoch model I submitted got {{results.random.epoch10.greedy.word_accuracy:.0%}}: it was
the right network, stopped too early."""),

("md", """## References

Géron, A. (2019). Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow (2nd ed.). O'Reilly. Chapters 14
and 15.

Graves, A., Fernández, S., Gomez, F., and Schmidhuber, J. (2006). Connectionist temporal classification: Labelling
unsegmented sequence data with recurrent neural networks. Proceedings of the 23rd International Conference on Machine
Learning, 369-376.

Marti, U.-V., and Bunke, H. (2002). The IAM-database: An English sentence database for offline handwriting
recognition. International Journal on Document Analysis and Recognition, 5(1), 39-46.

Nain, A. K., and Paul, S. (2021). Handwriting recognition. Keras code examples. https://keras.io/examples/vision/handwriting_recognition/

Shi, B., Bai, X., and Yao, C. (2017). An end-to-end trainable neural network for image-based sequence recognition and
its application to scene text recognition. IEEE Transactions on Pattern Analysis and Machine Intelligence, 39(11),
2298-2304.

FTEC 6319 Fundamentals of Machine Learning, UT Dallas, week 6 slides: Deep Learning (2), convolutional and recurrent
networks."""),
]


def build(ctx: dict) -> nbf.NotebookNode:
    cells = []
    for kind, text in CELLS:
        if kind == "md":
            cells.append(nbf.v4.new_markdown_cell(render_text(text, ctx)))
        else:
            cells.append(nbf.v4.new_code_cell(text))
    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    return nb


def markdown_of(nb) -> list[str]:
    return [c["source"] for c in nb["cells"] if c["cell_type"] == "markdown"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    nb = build(load_context(ROOT))
    if args.check:
        current = nbf.read(OUT, as_version=4) if OUT.exists() else None
        if current is None or markdown_of(current) != markdown_of(nb):
            print("out of date:", OUT.relative_to(ROOT))
            sys.exit(1)
        print("up to date")
    else:
        OUT.parent.mkdir(exist_ok=True)
        nbf.write(nb, OUT)
        print(OUT.relative_to(ROOT))
