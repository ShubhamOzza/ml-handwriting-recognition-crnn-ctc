# How well does a small CRNN read handwritten words, and what did my 10-epoch submission actually achieve?

For the Hands-on Project in Fundamentals of Machine Learning (UT Dallas, Fall 2025) I submitted the Keras example
"Handwriting recognition" by A. K. Nain and Sayak Paul, run with 10 epochs and saved without
outputs, and two slide decks. None of them reports a result. This repository rebuilds the model in PyTorch, trains it
for 50 epochs on the IAM word images and measures it, including the model I submitted.

Full write-up with every table and chart: [`notebooks/Handwriting_Recognition_CRNN_CTC.ipynb`](notebooks/Handwriting_Recognition_CRNN_CTC.ipynb)
(project page: [shubhamozza.github.io/ml-handwriting-recognition-crnn-ctc](https://shubhamozza.github.io/ml-handwriting-recognition-crnn-ctc/)).

## The story in one minute

1. The model I submitted, stopped at epoch 10, reads
   50.7% of 4,823 test words
   exactly right, with a character error rate (CER) of 0.273.
2. The same network at its best validation epoch (49) reads
   71.8%, CER 0.127. Guessing
   "the" every time gets 5.2%.
3. Snapping each prediction to the nearest training word raises word accuracy to
   80.5% but makes the CER slightly worse
   (0.129).
4. Short words are easy (90% for two or three letters) and long ones
   hard (20% for ten or more).
5. Keeping each handwritten page on one side of the split moves the CER by +0.003, with a
   bootstrap interval from -0.006 to +0.012: no measurable
   difference.

![Sixteen test words and the model's readings](figures/fig1_test_predictions.png)

## Results

| Model | Test CER | Word accuracy | Mean edit distance |
|---|---|---|---|
| Most frequent word ("the") | 0.936 | 5.2% | 3.88 |
| CRNN, 10 epochs (as submitted) | 0.273 | 50.7% | 1.13 |
| CRNN, best of 50 epochs (epoch 49) | 0.127 | 71.8% | 0.53 |
| Best CRNN + lexicon decoding | 0.129 | 80.5% | 0.54 |
| Best CRNN, by-form split (epoch 44) | 0.130 | 70.2% | 0.56 |
| Best CRNN, by-form split + lexicon | 0.138 | 77.8% | 0.60 |

![Training curves](figures/fig2_training_curves.png)

| Word length | Test words | CER | Word accuracy |
|---|---|---|---|
| 1 | 706 | 0.072 | 92.8% |
| 2-3 | 1,711 | 0.053 | 90.2% |
| 4-6 | 1,482 | 0.128 | 62.6% |
| 7-9 | 718 | 0.160 | 40.9% |
| 10+ | 206 | 0.204 | 20.4% |

![Word accuracy by length](figures/fig3_accuracy_by_length.png)

## Claims registered before any training run

| Claim | Statement | Blind | Result |
|---|---|---|---|
| c1 | The 50-epoch model (best validation CER) has a lower test CER than the 10-epoch model I submitted | yes | holds |
| c2 | The best model's test CER on the random split is at or below 0.15 | yes | holds |
| c3 | Lexicon decoding raises test word accuracy by at least 2 points over greedy decoding | yes | holds |
| c4 | Test CER is higher on the by-form split than on the random split | yes | holds |
| c5 | Both CRNN models beat the most-frequent-word baseline on test word accuracy by more than 30 points | yes | holds |

5 of 5 hold. c4 holds on a gap whose interval spans zero; the
bootstrap was added after the results.

## Data and method

The IAM Handwriting Database word images (Marti and Bunke, 2002), in the copy the Keras example downloads. I keep the
96,456 words whose segmentation is marked "ok" and split them as the example does (numpy
seed 42, 90 / 5 / 5), and a second time by handwritten page. Images are resized to 32 x 128
without stretching and padded with zeros. The CRNN has two convolution blocks, a dense layer and two bidirectional
LSTMs, trained with CTC loss (Graves et al., 2006) and Adam for 50 epochs; the weights with the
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
