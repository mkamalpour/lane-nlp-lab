# Matched CPU benchmark

The benchmark evaluates three TF-IDF classifiers, CNN, mean-embedding cross-entropy, and three local LANE conditions. It starts with cached SST-5 and GoEmotions, selects one stratified 4,096-row training sample per dataset with split seed 0, and evaluates each selected model on the supplied test split. Neural validation uses the full supplied validation split. All methods in a dataset × noise × seed group share the same training rows and corrupted labels.

## What follows the paper

The benchmark follows the paper's original-label, 20%, and 40% training-label shuffle conditions. Labels in the held-out splits stay as supplied. LANE uses signed label-aware margins based on an auxiliary classifier, a running average per example, and Gaussian loss reweighting below the mean of negative margins. The two local ablations disable either semantic margin scaling or ALM-based cross-entropy weighting. The no-semantic-margin condition retains auxiliary probabilities in the contrastive objective. Scores use accuracy as the SST-5 paper metric and weighted F1 as the GoEmotions paper metric. [Published paper](https://www.cs.uic.edu/~cornelia/papers/2026_LANE_ICLR.pdf)

## Local CPU decisions

- Three seeds (0–2), 4,096 training rows, and three epochs instead of the full-split BERT protocol.
- Mean-pooled trainable embeddings replace both BERT encoders. CNN uses the same token inputs with its own architecture.
- Training-only unigram vocabulary up to 8,000 entries, 48 tokens per text, and batch size 64. Shared tokenization is computed once per dataset. TF-IDF is also fitted once per dataset with unigrams and bigrams, sublinear term frequency, and a 50,000-feature cap.
- Classical models use fixed settings. Logistic regression uses a 500-iteration limit, and linear SVM and multinomial Naive Bayes use the installed scikit-learn defaults. Neural checkpoints are selected by validation macro-F1.
- Training uses unaugmented text. The authors report using synonym replacement, SwitchOut, and English–German–English backtranslation, with batches of 32 original examples and 256 total examples including augmentations. Those translation and augmentation runs are outside this benchmark. [Paper submission, implementation details](https://openreview.net/pdf/184dfc49f9ca96d8ed9f80cccb44a5ee1c6f9ca0.pdf#page=6)
- PyTorch and numerical libraries are limited to two threads. Per-model runtime excludes shared feature setup, which has its own CSV field.

## Replay

Run from the repository root in PowerShell. Use a fresh output filename to keep the original measurements.

```powershell
& H:\Lane_cache\env\python.exe -B scripts/run_cpu_benchmark.py --output H:\Lane_cache\results\cpu-benchmark\replay.csv
```

The default output is `H:\Lane_cache\results\cpu-benchmark\matched.csv`. The complete grid contains 144 rows, with eight methods across two datasets, three noise conditions, and three seeds. ALM ROC-AUC and precision among the lowest-scoring 5% use the known synthetic changed-label mask. These fields are empty at 0% noise. An unchanged example may still have annotation noise in the source dataset.

## Selected per-class errors

These are test confusion counts from the 20% paper-shuffle condition at seed 0. They illustrate errors in SST-5 logistic regression and GoEmotions linear SVM. Each row gives the true label and the most frequent wrong prediction. The GoEmotions rows focus on rare labels and neutral.

| Dataset | True label | Test support | Correct | Most frequent wrong prediction |
|---|---|---:|---:|---|
| SST-5 | Very negative | 279 | 9 | Negative (182) |
| SST-5 | Negative | 633 | 377 | Positive (205) |
| SST-5 | Neutral | 389 | 31 | Positive (183) |
| SST-5 | Positive | 510 | 348 | Negative (119) |
| SST-5 | Very positive | 399 | 55 | Positive (262) |
| GoEmotions | Grief | 2 | 0 | Neutral (2) |
| GoEmotions | Nervousness | 12 | 0 | Neutral (11) |
| GoEmotions | Pride | 7 | 0 | Neutral (5) |
| GoEmotions | Relief | 7 | 0 | Neutral (5) |
| GoEmotions | Neutral | 1,606 | 1,364 | Admiration (45) |

The SST-5 fit often collapsed extreme sentiment into its adjacent category. The GoEmotions fit frequently assigned selected rare emotions to neutral. This helps explain why weighted F1 alone can conceal weak minority-class performance.

## Results

Scores are mean ? sample standard deviation over three seeds. Classification scores are percentages. Times summarize per-run fit and evaluation on two CPU threads and exclude the shared feature pass.

### SST-5

Mean realized noise was 15.62% and 31.85% for the requested 20% and 40% conditions.

| Method | 0% | 20% | 40% | Mean seconds |
|---|---:|---:|---:|---:|
| Logistic regression | 37.42 ± 0.00 | 36.80 ± 0.52 | 33.80 ± 0.74 | 0.82 |
| Naive Bayes | 36.38 ± 0.00 | 35.23 ± 0.32 | 32.46 ± 1.27 | 0.02 |
| Linear SVM | 38.33 ± 0.00 | 35.84 ± 0.20 | 32.35 ± 0.39 | 0.06 |
| CNN | 27.09 ± 1.68 | 27.32 ± 2.61 | 28.19 ± 1.18 | 3.78 |
| Mean-embedding CE | 27.04 ± 0.73 | 26.91 ± 0.21 | 26.18 ± 1.07 | 0.55 |
| Gaussian LANE | 25.85 ± 0.91 | 26.38 ± 0.75 | 26.00 ± 1.12 | 0.87 |
| LANE without semantic margins | 26.32 ± 1.40 | 26.61 ± 0.79 | 26.43 ± 1.04 | 0.86 |
| LANE without ALM weighting | 26.11 ± 1.28 | 26.03 ± 0.71 | 26.14 ± 0.80 | 0.80 |

Paired Gaussian LANE minus CE differences on the primary metric, in percentage points.

| Requested shuffle | Difference | Gaussian LANE ALM ROC-AUC | Gaussian LANE precision at lowest 5% |
|---|---:|---:|---:|
| 0% | -1.19 ± 0.19 | — | — |
| 20% | -0.53 ± 0.54 | 51.27 ± 0.73 | 15.85 ± 1.42 |
| 40% | -0.18 ± 1.53 | 51.96 ± 0.46 | 33.33 ± 1.77 |

### GoEmotions

Mean realized noise was 17.15% and 33.70% for the requested 20% and 40% conditions.

| Method | 0% | 20% | 40% | Mean seconds |
|---|---:|---:|---:|---:|
| Logistic regression | 31.52 ± 0.00 | 28.95 ± 0.13 | 26.20 ± 0.27 | 5.37 |
| Naive Bayes | 19.94 ± 0.00 | 18.95 ± 0.02 | 18.17 ± 0.03 | 0.03 |
| Linear SVM | 47.33 ± 0.00 | 42.90 ± 0.73 | 37.86 ± 0.78 | 0.18 |
| CNN | 26.77 ± 2.05 | 25.04 ± 1.44 | 21.71 ± 0.69 | 4.68 |
| Mean-embedding CE | 19.45 ± 0.77 | 18.58 ± 0.66 | 18.42 ± 0.44 | 0.56 |
| Gaussian LANE | 19.03 ± 0.73 | 18.84 ± 0.95 | 18.52 ± 0.64 | 0.99 |
| LANE without semantic margins | 19.14 ± 0.73 | 18.83 ± 1.00 | 18.61 ± 0.72 | 0.96 |
| LANE without ALM weighting | 19.44 ± 0.90 | 18.96 ± 0.73 | 18.69 ± 0.59 | 0.93 |

Paired Gaussian LANE minus CE differences on the primary metric, in percentage points.

| Requested shuffle | Difference | Gaussian LANE ALM ROC-AUC | Gaussian LANE precision at lowest 5% |
|---|---:|---:|---:|
| 0% | -0.43 ± 0.38 | — | — |
| 20% | 0.26 ± 0.82 | 55.68 ± 1.01 | 23.53 ± 2.45 |
| 40% | 0.09 ± 0.49 | 55.51 ± 1.05 | 41.67 ± 2.73 |

## Interpretation

At 20% requested noise, Logistic regression led SST-5 on accuracy (36.80%). Gaussian LANE minus matched CE was -0.53 ± 0.54 points at 20% and -0.18 ± 1.53 points at 40%.
At 20% requested noise, Linear SVM led GoEmotions on weighted f1 (42.90%). Gaussian LANE minus matched CE was 0.26 ± 0.82 points at 20% and 0.09 ± 0.49 points at 40%.

Gaussian LANE did not show a consistent improvement over matched CE. At 20% requested noise, Gaussian LANE's ALM ROC-AUC was 51.27% on SST-5 and 55.68% on GoEmotions. Its bottom-5% precision was 15.85% and 23.53%, respectively, versus realized corruption rates of 15.62% and 17.15%. The results apply to the capped mean-embedding comparison. The paper's dual-BERT and augmentation settings require a separate evaluation.

<details>
<summary>All metrics by method and noise condition</summary>

| Dataset | Requested shuffle | Method | Accuracy | Macro-F1 | Weighted F1 | Seconds | Noise ROC-AUC | Precision at lowest 5% |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| SST-5 | 0% | Logistic regression | 37.42 ± 0.00 | 26.92 ± 0.00 | 31.52 ± 0.00 | 0.77 ± 0.02 | — | — |
| SST-5 | 0% | Naive Bayes | 36.38 ± 0.00 | 19.90 ± 0.00 | 25.64 ± 0.00 | 0.02 ± 0.00 | — | — |
| SST-5 | 0% | Linear SVM | 38.33 ± 0.00 | 35.24 ± 0.00 | 37.28 ± 0.00 | 0.06 ± 0.00 | — | — |
| SST-5 | 0% | CNN | 27.09 ± 1.68 | 19.95 ± 0.66 | 22.81 ± 0.66 | 4.14 ± 0.71 | — | — |
| SST-5 | 0% | Mean-embedding CE | 27.04 ± 0.73 | 16.37 ± 1.46 | 20.25 ± 1.28 | 0.70 ± 0.38 | — | — |
| SST-5 | 0% | Gaussian LANE | 25.85 ± 0.91 | 15.67 ± 1.57 | 19.35 ± 1.27 | 0.86 ± 0.09 | — | — |
| SST-5 | 0% | LANE without semantic margins | 26.32 ± 1.40 | 15.89 ± 1.43 | 19.58 ± 1.15 | 0.84 ± 0.02 | — | — |
| SST-5 | 0% | LANE without ALM weighting | 26.11 ± 1.28 | 16.12 ± 1.39 | 19.78 ± 1.19 | 0.78 ± 0.00 | — | — |
| SST-5 | 20% | Logistic regression | 36.80 ± 0.52 | 26.31 ± 0.68 | 30.72 ± 0.70 | 0.95 ± 0.06 | — | — |
| SST-5 | 20% | Naive Bayes | 35.23 ± 0.32 | 18.91 ± 0.20 | 24.48 ± 0.24 | 0.02 ± 0.00 | — | — |
| SST-5 | 20% | Linear SVM | 35.84 ± 0.20 | 32.82 ± 0.32 | 34.93 ± 0.06 | 0.06 ± 0.00 | — | — |
| SST-5 | 20% | CNN | 27.32 ± 2.61 | 18.69 ± 2.57 | 21.29 ± 2.47 | 3.61 ± 0.12 | — | — |
| SST-5 | 20% | Mean-embedding CE | 26.91 ± 0.21 | 16.32 ± 1.47 | 20.18 ± 1.26 | 0.48 ± 0.03 | 52.19 ± 1.05 | 15.52 ± 2.83 |
| SST-5 | 20% | Gaussian LANE | 26.38 ± 0.75 | 15.95 ± 1.38 | 19.70 ± 1.02 | 0.88 ± 0.07 | 51.27 ± 0.73 | 15.85 ± 1.42 |
| SST-5 | 20% | LANE without semantic margins | 26.61 ± 0.79 | 15.98 ± 1.51 | 19.75 ± 1.12 | 0.93 ± 0.04 | 51.17 ± 0.89 | 14.87 ± 1.50 |
| SST-5 | 20% | LANE without ALM weighting | 26.03 ± 0.71 | 15.95 ± 1.10 | 19.63 ± 0.82 | 0.87 ± 0.05 | 51.47 ± 0.56 | 15.52 ± 1.13 |
| SST-5 | 40% | Logistic regression | 33.80 ± 0.74 | 22.99 ± 0.66 | 27.35 ± 0.69 | 0.75 ± 0.04 | — | — |
| SST-5 | 40% | Naive Bayes | 32.46 ± 1.27 | 17.40 ± 0.68 | 22.45 ± 0.93 | 0.02 ± 0.00 | — | — |
| SST-5 | 40% | Linear SVM | 32.35 ± 0.39 | 29.24 ± 0.15 | 31.34 ± 0.23 | 0.07 ± 0.01 | — | — |
| SST-5 | 40% | CNN | 28.19 ± 1.18 | 16.77 ± 1.45 | 20.70 ± 1.15 | 3.59 ± 0.05 | — | — |
| SST-5 | 40% | Mean-embedding CE | 26.18 ± 1.07 | 16.30 ± 1.44 | 19.95 ± 1.34 | 0.47 ± 0.04 | 52.21 ± 0.39 | 35.29 ± 3.06 |
| SST-5 | 40% | Gaussian LANE | 26.00 ± 1.12 | 15.90 ± 0.98 | 19.60 ± 0.60 | 0.86 ± 0.06 | 51.96 ± 0.46 | 33.33 ± 1.77 |
| SST-5 | 40% | LANE without semantic margins | 26.43 ± 1.04 | 15.77 ± 1.37 | 19.58 ± 0.89 | 0.82 ± 0.02 | 52.09 ± 0.34 | 34.64 ± 1.23 |
| SST-5 | 40% | LANE without ALM weighting | 26.14 ± 0.80 | 16.30 ± 0.88 | 19.95 ± 0.58 | 0.76 ± 0.02 | 51.86 ± 0.45 | 33.82 ± 2.55 |
| GoEmotions | 0% | Logistic regression | 43.66 ± 0.00 | 11.69 ± 0.00 | 31.52 ± 0.00 | 5.26 ± 0.05 | — | — |
| GoEmotions | 0% | Naive Bayes | 35.95 ± 0.00 | 2.94 ± 0.00 | 19.94 ± 0.00 | 0.03 ± 0.00 | — | — |
| GoEmotions | 0% | Linear SVM | 52.44 ± 0.00 | 31.26 ± 0.00 | 47.33 ± 0.00 | 0.16 ± 0.00 | — | — |
| GoEmotions | 0% | CNN | 39.88 ± 2.30 | 7.85 ± 1.55 | 26.77 ± 2.05 | 4.71 ± 0.06 | — | — |
| GoEmotions | 0% | Mean-embedding CE | 30.14 ± 3.77 | 3.36 ± 0.53 | 19.45 ± 0.77 | 0.56 ± 0.04 | — | — |
| GoEmotions | 0% | Gaussian LANE | 27.01 ± 4.30 | 3.56 ± 0.52 | 19.03 ± 0.73 | 0.93 ± 0.08 | — | — |
| GoEmotions | 0% | LANE without semantic margins | 27.41 ± 4.76 | 3.58 ± 0.48 | 19.14 ± 0.73 | 0.88 ± 0.00 | — | — |
| GoEmotions | 0% | LANE without ALM weighting | 28.44 ± 4.82 | 3.64 ± 0.40 | 19.44 ± 0.90 | 0.86 ± 0.02 | — | — |
| GoEmotions | 20% | Logistic regression | 41.89 ± 0.14 | 9.22 ± 0.08 | 28.95 ± 0.13 | 5.26 ± 0.33 | — | — |
| GoEmotions | 20% | Naive Bayes | 35.40 ± 0.01 | 2.33 ± 0.02 | 18.95 ± 0.02 | 0.04 ± 0.01 | — | — |
| GoEmotions | 20% | Linear SVM | 48.61 ± 0.70 | 26.11 ± 0.95 | 42.90 ± 0.73 | 0.19 ± 0.02 | — | — |
| GoEmotions | 20% | CNN | 38.82 ± 1.25 | 6.67 ± 1.06 | 25.04 ± 1.44 | 4.77 ± 0.15 | — | — |
| GoEmotions | 20% | Mean-embedding CE | 27.71 ± 3.14 | 3.07 ± 0.31 | 18.58 ± 0.66 | 0.58 ± 0.02 | 57.08 ± 1.03 | 23.53 ± 1.96 |
| GoEmotions | 20% | Gaussian LANE | 27.51 ± 5.00 | 3.34 ± 0.54 | 18.84 ± 0.95 | 1.12 ± 0.31 | 55.68 ± 1.01 | 23.53 ± 2.45 |
| GoEmotions | 20% | LANE without semantic margins | 27.96 ± 5.13 | 3.30 ± 0.51 | 18.83 ± 1.00 | 1.13 ± 0.31 | 56.31 ± 0.95 | 24.35 ± 2.70 |
| GoEmotions | 20% | LANE without ALM weighting | 28.03 ± 4.84 | 3.34 ± 0.52 | 18.96 ± 0.73 | 1.03 ± 0.11 | 55.74 ± 1.02 | 24.02 ± 1.96 |
| GoEmotions | 40% | Logistic regression | 39.82 ± 0.24 | 7.18 ± 0.19 | 26.20 ± 0.27 | 5.61 ± 0.24 | — | — |
| GoEmotions | 40% | Naive Bayes | 35.00 ± 0.01 | 1.87 ± 0.01 | 18.17 ± 0.03 | 0.03 ± 0.00 | — | — |
| GoEmotions | 40% | Linear SVM | 44.47 ± 0.81 | 20.60 ± 0.77 | 37.86 ± 0.78 | 0.18 ± 0.01 | — | — |
| GoEmotions | 40% | CNN | 36.90 ± 0.53 | 4.21 ± 0.35 | 21.71 ± 0.69 | 4.56 ± 0.06 | — | — |
| GoEmotions | 40% | Mean-embedding CE | 27.73 ± 2.91 | 2.96 ± 0.22 | 18.42 ± 0.44 | 0.54 ± 0.02 | 56.99 ± 1.02 | 43.30 ± 1.98 |
| GoEmotions | 40% | Gaussian LANE | 27.28 ± 4.02 | 3.11 ± 0.44 | 18.52 ± 0.64 | 0.91 ± 0.01 | 55.51 ± 1.05 | 41.67 ± 2.73 |
| GoEmotions | 40% | LANE without semantic margins | 27.65 ± 4.56 | 3.14 ± 0.45 | 18.61 ± 0.72 | 0.88 ± 0.01 | 56.18 ± 1.06 | 44.12 ± 0.85 |
| GoEmotions | 40% | LANE without ALM weighting | 28.53 ± 4.63 | 3.06 ± 0.47 | 18.69 ± 0.59 | 0.88 ± 0.02 | 55.58 ± 1.00 | 40.36 ± 3.68 |

</details>
