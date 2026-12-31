# Model card: CRNN-CTC handwritten word reader

## What the model does

It reads one handwritten English word from a grayscale image and returns the text. It is the CRNN from the Keras
example "Handwriting recognition" (Nain and Paul, 2021), rebuilt in PyTorch for a class project. It is a learning
project, not a production OCR system.

## Architecture and training

Input 32 x 128 pixels, aspect ratio kept and padded with zeros. Two 3 x 3 convolutions ([32, 64]
filters) with 2 x 2 max pooling, a dense layer of 64 units, bidirectional LSTMs of
[128, 64] units, and a softmax over 78 characters plus the CTC blank
at each of 32 time steps. Trained with CTC loss and Adam (learning rate 0.001, batch
64) for 50 epochs on CPU; the weights with the lowest validation CER
are kept. Greedy decoding, optionally followed by snapping to the nearest training word.

## Data

IAM Handwriting Database word images (Marti and Bunke, 2002), the 96,456 words marked "ok".
Training uses 86,808 words of the random split (the example's) or
86,656 of the split by handwritten page.

## Evaluation

| Model | Test words | CER | Word accuracy |
|---|---|---|---|
| Most frequent word | 4,823 | 0.936 | 5.2% |
| Epoch 10 (as submitted) | 4,823 | 0.273 | 50.7% |
| Best, random split | 4,823 | 0.127 | 71.8% |
| Best + lexicon | 4,823 | 0.129 | 80.5% |
| Best, by-form split | 5,013 | 0.130 | 70.2% |

## Limits

* Word accuracy falls from 93% on one-character words to
  20% on words of ten or more.
* Words missing from training (6.9% of the test split) are read right
  28% of the time, and never with the lexicon.
* IAM is a set of English forms copied out by hand in a fixed setting. Other scripts, languages, cheques or forms
  would need new training data.
* Neither split separates writers, so the scores may be higher than on a new writer's hand.

## References

* Graves, A., Fernández, S., Gomez, F., and Schmidhuber, J. (2006). Connectionist temporal classification. ICML 2006.
* Marti, U.-V., and Bunke, H. (2002). The IAM-database. International Journal on Document Analysis and Recognition,
  5(1), 39-46.
* Nain, A. K., and Paul, S. (2021). Handwriting recognition. Keras code examples.
