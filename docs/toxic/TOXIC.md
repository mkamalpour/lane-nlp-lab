# Toxic comment classification (multilabel)

Re-run of Basheer et al., "A Lightweight FastText-BiLSTM Framework With Bahdanau Attention for Efficient Multilabel Toxic Comment Classification", IET Software 2026. The code is written from the paper's description; it is not the authors' code.

## Model

Lowercase, remove links, punctuation and stop words, lemmatize. Vocabulary 60,000, length 200, FastText 300d (fine-tuned). Two-layer BiLSTM (256 per direction), Bahdanau attention, layer norm, 256 and 128 GELU layers, one sigmoid per label. Label smoothing, AdamW, OneCycle (max 2e-3), gradient clipping 1.0, mixed precision, early stopping on validation ROC-AUC (patience 4, up to 20 epochs), batch 512. Split 70/15/15.

## Data

- Jigsaw `train.csv`: 159,571 comments, six labels (toxic 15,294, severe_toxic 1,595, obscene 8,449, threat 478, insult 7,877, identity_hate 1,405). Kaggle "Toxic Comment Classification Challenge".
- Vectors: `wiki-news-300d-1M-subword.vec.zip` from fasttext.cc.
- NLTK `stopwords` and `wordnet`. Without WordNet the run skips lemmatizing and records `lemmatized: false`.

## Run

```powershell
python scripts/run_toxic_comments.py --data train.csv --vectors wiki-news-300d-1M-subword.vec.zip --seed 42
```

Own data: a CSV with a text column and one or more 0/1 columns.

```powershell
python scripts/run_toxic_comments.py --data mine.csv --text-column text --labels sports politics
```

Results (JSON, default `<cache>/results/toxic/toxic_results.json`) hold test scores at threshold 0.5, scores with one threshold per label chosen on validation, per-label precision/recall/F1 and parameter counts.

## Results

Test set, threshold 0.5, mean of seeds 42, 1 and 2, RTX 4070.

| FastText + | Hamming | Micro F1 | Macro F1 | ROC-AUC | Macro F1, tuned thresholds |
|---|---:|---:|---:|---:|---:|
| CNN | 0.0180 | 0.732 | 0.523 | 0.9791 | 0.619 |
| LSTM | 0.0193 | 0.713 | 0.395 | 0.9680 | 0.507 |
| BiGRU | 0.0193 | 0.718 | 0.458 | 0.9749 | 0.570 |
| BiLSTM | 0.0188 | 0.718 | 0.411 | 0.9694 | 0.544 |
| BiLSTM + attention | 0.0185 | 0.722 | 0.430 | 0.9744 | 0.539 |
| Paper, BiLSTM + attention | 0.0179 | 0.739 | 0.491 | 0.9792 | - |

- The CNN beat the attention model here on micro F1, macro F1 and ROC-AUC. In the paper the attention model has the best micro F1 and Hamming loss.
- Threat F1 at 0.5 is 0.00 for the attention model in all three seeds (about 0.12 with tuned thresholds).
- Tuned thresholds raise macro F1 but can lower micro F1 (attention: 0.722 to 0.693).
- Parameters here are 18.6 M (CNN) to 21.0 M (attention).

## Limits

One dataset, English only, three seeds, no significance test. Preprocessing details the paper does not give may explain differences (assumption).
