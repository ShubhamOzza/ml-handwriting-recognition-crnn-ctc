# Model card: CRNN-CTC handwritten word reader

## What the model does

It reads one handwritten English word from a grayscale image and returns the text. It is the CRNN from the Keras
example "Handwriting recognition" (Nain and Paul, 2021), rebuilt in PyTorch for a class project. It is a learning
project, not a production OCR system.

## Architecture and training

Input 32 x 128 pixels, aspect ratio kept and padded with zeros. Two 3 x 3 convolutions ({{config.model.conv_filters}}
filters) with 2 x 2 max pooling, a dense layer of {{config.model.dense_units}} units, bidirectional LSTMs of
{{config.model.lstm_units}} units, and a softmax over {{results.random.profile.n_chars}} characters plus the CTC blank
at each of 32 time steps. Trained with CTC loss and Adam (learning rate {{config.training.learning_rate}}, batch
{{config.training.batch_size}}) for {{config.training.epochs}} epochs on CPU; the weights with the lowest validation CER
are kept. Greedy decoding, optionally followed by snapping to the nearest training word.

## Data

IAM Handwriting Database word images (Marti and Bunke, 2002), the {{results.random.profile.n_ok:,}} words marked "ok".
Training uses {{results.random.profile.split_sizes.train:,}} words of the random split (the example's) or
{{results.by_form.profile.split_sizes.train:,}} of the split by handwritten page.

## Evaluation

| Model | Test words | CER | Word accuracy |
|---|---|---|---|
| Most frequent word | {{results.random.baseline.n:,}} | {{results.random.baseline.cer:.3f}} | {{results.random.baseline.word_accuracy:.1%}} |
| Epoch {{config.training.submitted_epochs}} (as submitted) | {{results.random.epoch10.greedy.n:,}} | {{results.random.epoch10.greedy.cer:.3f}} | {{results.random.epoch10.greedy.word_accuracy:.1%}} |
| Best, random split | {{results.random.best.greedy.n:,}} | {{results.random.best.greedy.cer:.3f}} | {{results.random.best.greedy.word_accuracy:.1%}} |
| Best + lexicon | {{results.random.best.lexicon.n:,}} | {{results.random.best.lexicon.cer:.3f}} | {{results.random.best.lexicon.word_accuracy:.1%}} |
| Best, by-form split | {{results.by_form.best.greedy.n:,}} | {{results.by_form.best.greedy.cer:.3f}} | {{results.by_form.best.greedy.word_accuracy:.1%}} |

## Limits

* Word accuracy falls from {{results.random.by_length.1.word_accuracy:.0%}} on one-character words to
  {{results.random.by_length.10+.word_accuracy:.0%}} on words of ten or more.
* Words missing from training ({{results.random.profile.test_oov_share:.1%}} of the test split) are read right
  {{results.random.oov.greedy.word_accuracy:.0%}} of the time, and never with the lexicon.
* IAM is a set of English forms copied out by hand in a fixed setting. Other scripts, languages, cheques or forms
  would need new training data.
* Neither split separates writers, so the scores may be higher than on a new writer's hand.

## References

* Graves, A., Fernández, S., Gomez, F., and Schmidhuber, J. (2006). Connectionist temporal classification. ICML 2006.
* Marti, U.-V., and Bunke, H. (2002). The IAM-database. International Journal on Document Analysis and Recognition,
  5(1), 39-46.
* Nain, A. K., and Paul, S. (2021). Handwriting recognition. Keras code examples.
