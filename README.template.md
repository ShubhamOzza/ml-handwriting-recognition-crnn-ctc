# How well does a small CRNN read handwritten words, and what did my 10-epoch submission actually achieve?

For the Hands-on Project in Fundamentals of Machine Learning (UT Dallas, Fall 2025) I submitted the Keras example
"Handwriting recognition" by A. K. Nain and Sayak Paul, run with {{targets.submitted.epochs}} epochs and saved without
outputs, and two slide decks. None of them reports a result. This repository rebuilds the model in PyTorch, trains it
for {{config.training.epochs}} epochs on the IAM word images and measures it, including the model I submitted.

Full write-up with every table and chart: [`notebooks/Handwriting_Recognition_CRNN_CTC.ipynb`](notebooks/Handwriting_Recognition_CRNN_CTC.ipynb)
(project page: [shubhamozza.github.io/ml-handwriting-recognition-crnn-ctc](https://shubhamozza.github.io/ml-handwriting-recognition-crnn-ctc/)).

## The story in one minute

1. The model I submitted, stopped at epoch {{config.training.submitted_epochs}}, reads
   {{results.random.epoch10.greedy.word_accuracy:.1%}} of {{results.random.profile.split_sizes.test:,}} test words
   exactly right, with a character error rate (CER) of {{results.random.epoch10.greedy.cer:.3f}}.
2. The same network at its best validation epoch ({{results.random.best_epoch}}) reads
   {{results.random.best.greedy.word_accuracy:.1%}}, CER {{results.random.best.greedy.cer:.3f}}. Guessing
   "{{results.random.baseline.word}}" every time gets {{results.random.baseline.word_accuracy:.1%}}.
3. Snapping each prediction to the nearest training word raises word accuracy to
   {{results.random.best.lexicon.word_accuracy:.1%}} but makes the CER slightly worse
   ({{results.random.best.lexicon.cer:.3f}}).
4. Short words are easy ({{results.random.by_length.2-3.word_accuracy:.0%}} for two or three letters) and long ones
   hard ({{results.random.by_length.10+.word_accuracy:.0%}} for ten or more).
5. Keeping each handwritten page on one side of the split moves the CER by {{results.prose.form_gap_cer:+.3f}}, with a
   bootstrap interval from {{results.form_gap_boot.lo:+.3f}} to {{results.form_gap_boot.hi:+.3f}}: no measurable
   difference.

![Sixteen test words and the model's readings](figures/fig1_test_predictions.png)

## Results

{{table:results}}

![Training curves](figures/fig2_training_curves.png)

{{table:by_length}}

![Word accuracy by length](figures/fig3_accuracy_by_length.png)

## Claims registered before any training run

{{table:claims}}

{{results.prose.n_hold}} of {{results.prose.n_claims}} hold. c4 holds on a gap whose interval spans zero; the
bootstrap was added after the results.

## Data and method

The IAM Handwriting Database word images (Marti and Bunke, 2002), in the copy the Keras example downloads. I keep the
{{results.random.profile.n_ok:,}} words whose segmentation is marked "ok" and split them as the example does (numpy
seed {{config.splits.random.seed}}, 90 / 5 / 5), and a second time by handwritten page. Images are resized to 32 x 128
without stretching and padded with zeros. The CRNN has two convolution blocks, a dense layer and two bidirectional
LSTMs, trained with CTC loss (Graves et al., 2006) and Adam for {{config.training.epochs}} epochs; the weights with the
lowest validation CER are kept. IAM is free for non-commercial research after registration, so the images are not in
this repository. See [MODEL_CARD.md](MODEL_CARD.md).

## References

* Géron, A. (2019). Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow (2nd ed.), chapters 14 and 15.
* Graves, A., Fernández, S., Gomez, F., and Schmidhuber, J. (2006). Connectionist temporal classification:
  Labelling unsegmented sequence data with recurrent neural networks. ICML 2006, 369-376.
* Marti, U.-V., and Bunke, H. (2002). The IAM-database: An English sentence database for offline handwriting
  recognition. International Journal on Document Analysis and Recognition, 5(1), 39-46.
* Nain, A. K., and Paul, S. (2021). Handwriting recognition. Keras code examples.
* Shi, B., Bai, X., and Yao, C. (2017). An end-to-end trainable neural network for image-based sequence recognition
  and its application to scene text recognition. IEEE TPAMI, 39(11), 2298-2304.

## Reproduce

```bash
pip install -r requirements.txt
PYTHONPATH=src python -m hwr.data             # downloads IAM words and caches 32 x 128 images in data/
PYTHONPATH=src python -m hwr.train random     # 50 epochs, a few minutes each on CPU
PYTHONPATH=src python -m hwr.train by_form
PYTHONPATH=src python -m hwr.run_all          # reports/results.json and the figures
python tools/render.py                        # README.md, docs/index.html, MODEL_CARD.md
python tools/make_notebook.py                 # the notebook; then run it with jupyter nbconvert --execute
python tools/make_card.py
pytest -q
```

## Files

[notebooks/Handwriting_Recognition_CRNN_CTC.ipynb](notebooks/Handwriting_Recognition_CRNN_CTC.ipynb) walks through
every step. [HISTORY.md](HISTORY.md) is the log and [docs/proposal.md](docs/proposal.md) the plan written before
training. The submitted notebook and decks are kept locally.
