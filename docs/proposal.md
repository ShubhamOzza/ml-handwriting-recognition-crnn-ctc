# Proposal: handwriting recognition with a CRNN and CTC, rebuilt

## The question

How well does the small CRNN from the Keras handwriting example read single handwritten words from the IAM database, and what did the 10-epoch version I submitted actually achieve?

## Where this starts

For the Hands-on Project in Fundamentals of Machine Learning (Fall 2025) I submitted the Keras example by A. K. Nain and Sayak Paul with `epochs = 10`, saved without outputs, and two slide decks. The decks describe the model but report no number, and one says it trained for 50+ epochs. So there is no result to check: this rebuild produces the first one.

## Plan

1. Same data and split as the example: the IAM word images marked "ok", shuffled with numpy seed 42 and split 90 / 5 / 5. Profile the images and labels.
2. Same preprocessing and model, in PyTorch (the venv has no TensorFlow): aspect-preserving resize to 32 x 128 with padding, two convolution blocks, two bidirectional LSTMs, CTC loss.
3. Train 50 epochs, keep the epoch-10 weights (the submitted model) and the weights with the lowest validation CER.
4. Baseline: predict the most frequent training word. Metrics: character error rate (CER), word accuracy and mean edit distance on the test split.
5. Two additions: lexicon decoding (snap each prediction to the nearest training word) and a split by handwritten page, so no page is in two splits.
6. Notebook, README, model card, research log and project page, every number from `reports/results.json`.

## Risks

- The random split puts words from the same page, and so the same writer, in train and test. The by-form split measures how much that flatters the score.
- CPU only: about three minutes an epoch, so two 50-epoch runs take five hours.
