# Subword Representations for Modern and Historical Javanese

Report and code for my Master of Computer Science research project at the University of Melbourne (2021).

> This repository is a fork of [claravania/subword-lstm-lm](https://github.com/claravania/subword-lstm-lm).
> The language-model code was written by Clara Vania and Adam Lopez for their paper
> "From Characters to Words to in Between: Do We Capture Morphology?" (ACL 2017).
> My project used their models to run new experiments on Javanese. My own changes are listed below.

## The project

Javanese has little digital text, and I could find no earlier NLP research on its historical form.
The project asks three questions:

1. Which subword representations work best for Javanese language models?
2. How well do models transfer between modern and historical text?
3. How do they cope with noisy text from optical character recognition (OCR)?

## What I did

- Built two datasets: about 2,800 historical documents (19th and early 20th century) from the
  sastra.org digital library, and about 25,600 Javanese Wikipedia articles.
- Replicated the published English and Turkish results first, to check the setup.
- Trained word, character-trigram and BPE models, composed by addition or a bidirectional LSTM,
  with three runs per configuration, and compared them by perplexity.
- Evaluated robustness to OCR noise using Tesseract output, synthetically corrupted text and
  BPE-Dropout.

## Findings

- Subword models generalised better than whole-word models, within and across the modern and
  historical sets.
- Models trained on Wikipedia transferred to historical text better than the reverse.
- BPE-Dropout handled noisy input best. On the historical test set it lowered perplexity
  from 33.4 to 26.9.
- BPE word vectors grouped words by form, while word and trigram vectors grouped them by meaning.

The full report is in [report/Research Report v1.pdf](report/Research%20Report%20v1.pdf).

## What is in this repository

- **Model and training code:** from the original project.
- **My changes:** the additive model (`add.py`) updated to a newer TensorFlow API, and an unused
  import removed from `test.py`.
- **Not included:** the datasets. The historical texts were used under the library's
  non-commercial terms, so they are not redistributed here.

## Running the models

The usage notes below are from the original project.

## Dependencies
1. Tensorflow (tested on v0.10.0)
2. Python 3

## Training
Use the script train.py to train a model. Below is an example to train a character bi-LSTM model for English.
```
python3 train.py --train_file=data/multi/en/train.txt \
					--dev_file=data/multi/en/dev.txt \
					--save_dir=model \
					--unit=char \
					--composition=bi-lstm \
					--rnn_size=200 \
					--batch_size=32 \
					--num_steps=20 \
					--learning_rate=1.0 \
					--decay_rate=0.5 \
					--keep_prob=0.5 \
					--lowercase \
					--SOS=true
```
Options for units are: **char**, **char-ngram**, **morpheme** (BPE/Morfessor), **oracle**, and **word**.  
Options for compositions are: **none** (word only), **bi-lstm**, and **addition**.

The **morpheme** representation uses BPE-like representation. Each word is replaced by its word segments, for example `imperfect` is written as `im@@perfect`, where `@@` denotes the segment boundary. You can use the segmentation tool provided in [here](http://www.aclweb.org/anthology/P16-1162) to preprocess your dataset.

In the **oracle** setting, you need to replace each word in the data with its morphological analysis. For example, in Czech the word `Dodavatel` is replaced by the following (note that the actual word form is not used for experiment):
```
word:Dodavatel+lemma:dodavatel+pos:NOUN+Animacy:Anim+Case:Nom+Gender:Masc+Negative:Pos+Number:Sing
```
Please look at train.py for more hyperparameter options.

## Testing
To test a model, run test.py.
```
python3 test.py --test_file=data/multi/en/test.txt \
					--save_dir=model
```

## Notes
Character-based bi-LSTM model:  
"Finding Function in Form: Compositional Character Models for Open Vocabulary Word Representation".  
http://www.cs.cmu.edu/~lingwang/papers/emnlp2015.pdf

Word segments (BPE) model:  
"Neural Machine Translation of Rare Words with Subword Units"  
http://www.aclweb.org/anthology/P16-1162

Character ngrams:  
The model first segments word into its character ngrams, e.g. cat = ('c', 'a', 't', '^c', 'ca', 'at', 't$). The embedding of the word is computed by summing up all the ngrams embeddings of the word.


## Reference

Vania, C., & Lopez, A. (2017). From Characters to Words to in Between: Do We Capture Morphology?
Proceedings of ACL 2017. doi:10.18653/v1/P17-1184
