# Research log

One entry per commit, mistakes included.

## Fall 2025: the submission

Hands-on Project, Fundamentals of Machine Learning. I ran the Keras example "Handwriting recognition" with
`epochs = 10`, saved the notebook without outputs, and made two decks. One deck says the model trained for 50+
epochs; the other has a placeholder where the results screenshot should go, and says the resize pads with white
pixels (the example pads with zeros, which is black). No result was reported anywhere.

## Pre-registration (commit 1)

Before any training run I wrote `config.yaml` (data, both splits, the example's model and training settings, greedy
and lexicon decoding, the most-frequent-word baseline) with five blind claims, and `docs/proposal.md`. I expected
about three minutes an epoch on CPU.

## Build (commit 2)

Data. I downloaded the example's IAM_Words.zip by hand into `data/raw` and wrote the reader and the 32 x 128 cache.
Two "ok" images cannot be opened and are skipped. The `python -m hwr.data` entry point that repeats the download was
written afterwards, following the same steps.

Model. The example is Keras and the project venv has no TensorFlow, so I rebuilt the network in PyTorch with the same
layers. Keras applies LSTM dropout to each layer's inputs; I apply it between layers. Tests check the resize, the
greedy decoder, the lexicon tie rule and the output shape.

Training. Both 50-epoch runs finished. One random-split epoch (epoch 10) took about nine hours because the process
stalled; its loss and CER sit in line with the epochs around it.

Results. All five claims hold. c4, a higher CER on the by-form split, holds by 0.003 on two different test sets, so
after seeing it I added a bootstrap interval (marked in `config.yaml` as added after the results), which spans zero.
I also switched the reported epoch time from the mean to the median because of the stalled epoch.

Figures. The training-curve title was too long for its panel and was shortened; the vertical grid lines ran through
the bars of the length chart and were removed.
