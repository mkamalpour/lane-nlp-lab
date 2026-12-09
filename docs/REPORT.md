# Learning with noisy labels on SST-5 and GoEmotions

## 1. Introduction

We evaluated how training-label corruption affects text classification and implemented core parts of Label-Aware Noise Elimination (LANE). The local study compared TF-IDF classifiers, full-split bag-of-words neural experiments, and capped BERT runs. We also tested sigmoid weighting as an alternative to Gaussian weighting. The report combines the saved assignment evidence with a fresh cache audit and a small CPU neural pilot. [ICLR 2026 paper](https://www.cs.uic.edu/~cornelia/papers/2026_LANE_ICLR.pdf)

## 2. Dataset analysis

The [complete seven-dataset audit](DATASET_ANALYSIS.md) includes one section per dataset, with every label's count and share by split, word-length statistics, and counts of repeated, conflicting, and cross-split text. The tables here summarize that evidence.

The current cache contains 3,024,901 examples across the seven datasets. The detailed analysis makes two practical issues visible. First, input length varies substantially: the training 95th percentile is 24 words for GoEmotions, 35 for SST-5, 370 for Yelp and 598 for IMDb. The neural pilot's 48-token cap should therefore be reconsidered before applying it to long reviews. Second, class balance differs sharply: the GoEmotions training split is 35.3% neutral and contains 39 grief examples, while all four AG News classes have equal support in both supplied splits. Compare per-class results and macro-F1 alongside the relevant paper metric.

The following counts and text statistics come from the historical dataset inventory.
| Dataset | Task | Classes | Train | Val | Test | Total | Vocab |
|---------|------|---------|-------|-----|------|-------|-------|
| SST-5 | Sentiment | 5 | 8,544 | 1,101 | 2,210 | 11,855 | 19,536 |
| GoEmotions | Emotion | 28 | 36,308 | 4,548 | 4,590 | 45,446 | 44,997 |
| Yelp Review Full | Rating | 5 | 560,000 | — | 50,000 | 610,000 | 221,510 |
| Yahoo Answers | Topic | 10 | 1,400,000 | — | 60,000 | 1,460,000 | 91,705 |
| DBpedia | Ontology | 14 | 560,000 | — | 70,000 | 630,000 | 189,551 |
| IMDB | Sentiment | 2 | 25,000 | — | 25,000 | 50,000 | 306,301 |
| AG News | Topic | 4 | 120,000 | — | 7,600 | 127,600 | 163,946 |

| Dataset | Type | Avg Length | Vocab Size | Type-Token | Class Balance |
|---------|------|------------|------------|------------|---------------|
| SST-5 | Sentiment | 19 words | 19K | 0.086 | Moderate skew |
| GoEmotions | Emotion | 13 words | 45K | 0.094 | Highly skewed (neutral 29%) |
| Yelp | Rating | 134 words | 222K | 0.037 | Balanced |
| Yahoo | Topic | 39 words | 92K | 0.094 | Balanced |
| DBpedia | Ontology | 46 words | 190K | 0.091 | Balanced |
| IMDB | Sentiment | 233 words | 306K | 0.039 | Balanced |
| AG News | Topic | 38 words | 164K | 0.034 | Balanced |

The paper benchmarks Empathetic Dialogues, GoEmotions, ISEAR, CancerEMO, RCV1, SciHTC, SST-5, Amazon Review, Yelp Review and Yahoo Answers. Four corresponding dataset families are cached locally. DBpedia, IMDb and AG News are additional datasets. The saved experiments cover SST-5 and GoEmotions.

The cached SST-5 training split has 1,092 very negative, 2,218 negative, 1,624 neutral, 2,322 positive and 1,288 very positive examples. The cached GoEmotions training split is skewed toward neutral (12,823 of 36,308), with 39 grief, 51 pride and 85 nervousness examples. This makes macro-F1 and weighted F1 informative together. Current Yelp Review Full contains 650,000 train and 50,000 test examples. The 560,000 training count above comes from the earlier report. All seven cached datasets successfully produced audits.

The assignment kept the supplied partitions and used single-label GoEmotions data. Only training labels were corrupted. Paper-style noise selects a seeded subset and permutes its labels, preserving the global label histogram. Selected rows can retain their labels, so the realized rate can be lower. The paper uses BERT tokenization and training-time synonym replacement, SwitchOut and backtranslation. The historical lab used deletion/swap. The current runner uses unaugmented inputs.

### Current cache quality audit

The audit compared complete cached splits. Repeated, overlapping, and conflicting counts refer to distinct nonblank normalized text keys. Overlap means a key appears in more than one supplied split. A conflict means the same key has more than one label. These flags support inspection and can also reflect annotation ambiguity or different records that happen to share text.

| Dataset | Median words by split (train / validation / test) | Blank text | Repeated keys | Cross-split keys | Conflicting keys |
|---|---|---:|---:|---:|---:|
| SST-5 | 18 / 19 / 18 | 0 | 12 | 3 | 0 |
| GoEmotions | 12 / 12 / 12 | 0 | 169 | 72 | 59 |
| Yelp Review Full | 99 / — / 99 | 0 | 83 | 15 | 28 |
| Yahoo Answers (title + body) | 19 / — / 19 | 0 | 12,460 | 1,132 | 3,859 |
| DBpedia | 46 / — / 46 | 0 | 113 | 18 | 0 |
| IMDb | 174 / — / 172 | 0 | 406 | 123 | 0 |
| AG News | 37 / — / 37 | 0 | 161 | 10 | 22 |

No missing labels appeared in the loaded splits. The old Yahoo Answers body-only adapter produced 631,655 blank training inputs and 27,106 blank test inputs, about 45% in each split. The new local title-plus-body policy gives nonblank text for every row in the cached split. We checked adding the best answer as well and found that it recovered zero additional blank rows. The title-plus-body input represents the question alone. This is a local decision and the revised Yahoo input has no classification results in this report. GoEmotions' short examples, 59 conflicting keys and severe class imbalance make per-class metrics helpful. No audit findings were used to retroactively remove rows from the archived benchmarks.

### Preprocessing procedure

1. **Load and validate supplied splits.** Read text and labels and verify split sizes, class counts, missing values and label coverage. Use the single-label GoEmotions subset. Keep a stable label mapping across splits.
2. **Profile text quality.** Normalize Unicode, case and whitespace in audit keys to detect repeated text, label conflicts and overlap. The audit keys are diagnostic. The historical records do not establish that duplicate rows were removed.
3. **Corrupt training labels only.** Use a seeded label permutation on a selected subset for the paper-style condition. Record requested and realized noise separately. Keep the validation and test labels as supplied.
4. **Build classifier inputs.** For classical experiments, fit TF-IDF vocabulary and IDF on training text, then transform the held-out splits with that vocabulary. For BERT, use the matching pretrained tokenizer with padding and truncation. The saved BERT ablation used a maximum length of 64.
5. **Account for augmentation.** The paper uses synonym replacement, SwitchOut and backtranslation during training. The historical local neural experiments used deletion/swap. The classical experiments used TF-IDF and the current LANE runner uses unaugmented inputs.
6. **Select and score.** Select settings using validation macro-F1 and evaluate the selected configuration on the held-out test split. Report accuracy and macro-F1 for both datasets, and use weighted F1 as GoEmotions' primary paper metric.

#### Paper alignment and experiment-specific inputs

| Stage | Paper-oriented procedure | Procedure used in this report |
|---|---|---|
| Dataset identity | Match the benchmark release, label space, and train/dev/test splits used for the target paper table. | The local assignment used the supplied SST-5 and single-label GoEmotions partitions. The cache audit separately profiles seven datasets. Matching a dataset name alone does not establish an identical benchmark. |
| Text diagnostics | Record input quality before choosing any changes that could affect the benchmark splits. | The current audit uses NFKC Unicode normalization, case folding, and collapsed whitespace to find repeated text. These transformations define audit keys. The archived results do not establish that the models received these normalized keys or that duplicates were removed. |
| Training labels | At 20% and 40% requested paper-style noise, select training rows and permute the labels of those rows. Keep original-label runs as a reference. | Local paper shuffle leaves the label histogram fixed and measures the fraction that actually changed. Symmetric, asymmetric, ordinal, centroid, and emotion-wheel conditions are separate experiments. GoEmotions' saved contrastive ablation realized 14.06% at 20% requested. |
| Classical features | TF-IDF serves as a course baseline for the same task and split. | Fit word unigram/bigram vocabulary and IDF on training text, with sublinear term frequency and a 50,000-feature cap. Transform validation and test using the fitted training vectorizer. |
| CPU neural features | The paper uses pretrained transformer inputs for LANE. | The CNN/RNN/LSTM pilot uses a training-only vocabulary, capped at 8,000 lowercase word tokens. It reserves IDs for padding and unknown words and truncates to 48 tokens. All three models see the same sampled training rows, labels, and encoded features per dataset. |
| BERT inputs | Match the authors' pretrained BERT tokenizer, truncation policy, maximum length and effective batch for the target experiment. | The saved contrastive ablation used the uncased BERT-base tokenizer and a maximum length of 64. The current workbench defaults to 128. These are local settings. |
| Training augmentation | The paper uses synonym replacement, SwitchOut, and backtranslation. Keep augmented views in training and preserve the original training example's label and identity for margin tracking. | The archived neural runs used deletion/swap. The current LANE runner and CPU neural pilot use unaugmented inputs. The paper's augmentation settings and backtranslation resources still need verification before claiming matched preprocessing. |
| Evaluation | Hold the benchmark and corruption realization fixed across methods, use the metric reported for that dataset, and summarize the five-run paper comparison. | The archive reports validation macro-F1 selection. The classical grids use three seeds, full-split bag-of-words uses five, and the CPU neural pilot uses one seed with full validation and test splits. SST-5's paper metric is accuracy and GoEmotions' is weighted F1. |

For a paper-aligned run, record the dataset revision and split counts, tokenizer revision and maximum length, augmentation method and settings, selected and changed training-row counts, seed, and test metric alongside each result. Keep the validation and test inputs on the same tokenizer and label mapping used for training. [Published LANE paper](https://www.cs.uic.edu/~cornelia/papers/2026_LANE_ICLR.pdf)

## 3. Classical text classification

Historical TF-IDF used training-only word unigrams and bigrams, sublinear term frequency and a 50,000-feature cap. Hyperparameters were selected by validation macro-F1. Test labels stayed as supplied. The course matrix used seeds 0–2 at 0%, 10%, 20%, and 40% requested noise. A separate paper-style shuffle grid evaluated 20% and 40%. The archive reports 342 completed fits plus six fixed-model GoEmotions runs. The larger supplemental GoEmotions grid completed 36 of 90.

The following results use 20% requested paper shuffle and three seeds. Realized noise averaged 15.7% on SST-5 and 17.0% on GoEmotions for this grid.

| Dataset | Classifier | Accuracy | Macro-F1 | Weighted F1 |
|---|---|---:|---:|---:|
| SST-5 | Logistic regression | 38.25 ± 0.73 | 34.50 ± 1.09 | 36.90 ± 0.91 |
| SST-5 | Linear SVM | 37.57 ± 1.12 | 34.53 ± 1.33 | 36.62 ± 1.16 |
| SST-5 | Multinomial Naive Bayes | 37.39 ± 0.28 | 30.63 ± 0.48 | 34.06 ± 0.38 |
| GoEmotions | Logistic regression | 53.09 ± 0.13 | 32.97 ± 0.54 | 48.49 ± 0.18 |
| GoEmotions | Linear SVM | 54.84 ± 0.35 | 36.95 ± 0.26 | 50.48 ± 0.46 |
| GoEmotions | Multinomial Naive Bayes | 43.23 ± 0.09 | 13.87 ± 0.17 | 32.90 ± 0.11 |

Logistic regression led these three SST-5 models on accuracy. Linear SVM led on GoEmotions weighted F1 and macro-F1. The archived validation-selected SVM scores at 40% requested shuffle were 35.81 ± 0.67 accuracy on SST-5 and 44.85 ± 0.53 weighted F1 on GoEmotions.

The detailed tables below include logistic regression, multinomial Naive Bayes, linear SVM, kNN, decision tree and random forest. Scores use percentages and sample standard deviations across completed seeds.

### Six-model classical comparison

The saved symmetric-flip grid gives a matched full-split comparison of all six methods at 20% realized training noise. Each row summarizes three seeds. The paper-shuffle results above use a separate corruption protocol.

| Dataset | Classifier | Accuracy | Macro-F1 | Weighted F1 |
|---|---|---:|---:|---:|
| GoEmotions | Decision Tree | 38.97 ± 0.31 | 24.77 ± 1.03 | 39.06 ± 0.16 |
| GoEmotions | Linear SVM | 55.70 ± 0.32 | 38.55 ± 0.20 | 52.18 ± 0.48 |
| GoEmotions | Logistic Regression | 54.82 ± 0.31 | 35.94 ± 0.86 | 50.89 ± 0.32 |
| GoEmotions | Naive Bayes | 45.77 ± 0.37 | 17.90 ± 0.46 | 36.64 ± 0.43 |
| GoEmotions | Random Forest | 53.73 ± 0.37 | 30.08 ± 0.63 | 46.58 ± 0.53 |
| GoEmotions | kNN | 46.62 ± 0.22 | 26.30 ± 0.29 | 41.26 ± 0.13 |
| SST-5 | Decision Tree | 25.69 ± 1.17 | 24.51 ± 0.92 | 25.82 ± 1.07 |
| SST-5 | Linear SVM | 36.97 ± 0.98 | 34.97 ± 1.08 | 36.57 ± 1.05 |
| SST-5 | Logistic Regression | 37.63 ± 1.34 | 35.18 ± 1.45 | 36.94 ± 1.37 |
| SST-5 | Naive Bayes | 37.47 ± 0.85 | 32.64 ± 0.71 | 35.42 ± 0.75 |
| SST-5 | Random Forest | 35.14 ± 1.09 | 29.21 ± 0.98 | 32.15 ± 1.00 |
| SST-5 | kNN | 34.81 ± 1.03 | 31.45 ± 1.22 | 33.57 ± 0.95 |

Linear SVM led this six-model comparison on GoEmotions weighted F1 and macro-F1. On SST-5, logistic regression gave the best accuracy and macro-F1 among these six under symmetric noise. Random forest was the strongest of the three additional methods on accuracy for both datasets.

The historical validation grids included Naive Bayes smoothing of 0.1, 0.5 or 1, logistic C of 0.5, 1 or 5, linear SVM C of 0.1, 0.5 or 1, cosine kNN with 1, 5, 15 or 31 neighbors, decision trees with depth 10, 30 or unlimited, and a 100-tree random forest. Logistic regression used L-BFGS for SST-5 and seeded SAGA for GoEmotions. Validation selected the settings within each method. The table uses the supplied held-out test labels.

### CPU neural pilot

The [CPU pilot recipe](CPU_PILOT.md) records the replay command and model settings.

This additional single-seed comparison uses the same stratified sample of 4,096 training rows per dataset across models with 20% requested paper shuffle. Validation and test splits were evaluated in full. All models used an 8,000-token cap fitted only on sampled training text, lowercase word tokens, unknown and padding IDs, and truncation to 48 tokens. Training used seed 0, two CPU threads, 32-dimensional embeddings and hidden states, three epochs, batches of 64, AdamW at 0.002, gradient clipping at 1.0, and validation macro-F1 to select the epoch. The recurrent models used two bidirectional layers. These are exploratory held-out scores, reported as percentages.

| Dataset | Model | Realized change | Accuracy | Macro-F1 | Weighted F1 |
|---|---|---:|---:|---:|---:|
| SST-5 | CNN | 15.72% | 28.87 | 15.91 | 19.21 |
| SST-5 | RNN | 15.72% | 24.66 | 12.46 | 15.87 |
| SST-5 | LSTM | 15.72% | 27.92 | 13.13 | 17.51 |
| GoEmotions | CNN | 17.41% | 38.17 | 7.22 | 25.52 |
| GoEmotions | RNN | 17.41% | 34.99 | 1.85 | 18.14 |
| GoEmotions | LSTM | 17.41% | 34.99 | 1.85 | 18.14 |

CNN led all three metrics within this pilot. On GoEmotions, RNN and LSTM matched the scores of always predicting neutral, which is 34.99% of that test set. The archived full-training TF-IDF scores use a larger training budget and should be read separately.

## 4. LANE experiments and conclusions

### Matched CPU follow-up

The follow-up completed 144 runs on two CPU threads, matching training rows and corruption masks across methods. It used three seeds and 0%, 20%, and 40% requested training shuffle, with 4,096 training rows, full held-out splits and three neural epochs. The four lightweight LANE conditions share a mean-embedding backbone.

At 20% requested noise, logistic regression led SST-5 on accuracy (36.80%). Gaussian LANE minus matched CE was −0.53 ± 0.54 points at 20% and −0.18 ± 1.53 points at 40%.

At 20% requested noise, linear SVM led GoEmotions on weighted F1 (42.90%). Gaussian LANE minus matched CE was +0.26 ± 0.82 points at 20% and +0.09 ± 0.49 points at 40%.

See the [matched CPU benchmark](CPU_BENCHMARK.md) for all test metrics, runtime, changed-label detection, per-class errors, and the exact boundary between paper and local settings.

LANE compares the assigned label's logit with the strongest competing logit. For negative margins, it divides by the auxiliary probability of the competitor. Averaging the adjusted margins over training gives each example's ALM. Gaussian weighting discounts low-ALM examples in cross-entropy, while label-aware contrastive learning uses auxiliary probabilities to structure representation learning. The paper tests ordinary cross-entropy, robust competitors, semantic scaling and ALM ablations, weight diagnostics, different backbones, thresholds and semantic corruption.

### How the local LANE conditions differ

| Condition | Margin used for tracking | Main cross-entropy | Other training terms |
|---|---|---|---|
| Mean-embedding CE | Ordinary margin for diagnostics | Unit weight | Main classifier only |
| Gaussian LANE | Label-aware margin | Gaussian ALM weights | Auxiliary CE and label-aware contrastive loss |
| LANE without semantic margins | Ordinary margin | Gaussian ALM weights | Auxiliary CE and contrastive loss still use auxiliary outputs |
| LANE without ALM weighting | Label-aware margin for diagnostics | Unit weight | Auxiliary CE and label-aware contrastive loss |

The current CPU runner divides a negative ordinary margin by the auxiliary competitor probability after applying a probability floor of 0.05. It accumulates the adjusted margin per training row. For Gaussian weighting, let $a$ be a row's running ALM and let $\mu$ and $\sigma^2$ be the estimated mean and variance of negative ALMs. Rows with $a$ below both zero and $\mu$ receive a Gaussian weight based on $(a-\mu)^2$ and $\sigma^2$, bounded below by 0.05. The matched benchmark uses historical statistics. This setup makes the comparison a test of the local model and loss under controlled corruption.

For the synthetic noise diagnostic, we rank training rows from lowest to highest ALM and compare that ranking with the indicator that the label actually changed during shuffling. ROC-AUC measures the quality of the full ranking. Precision at 5% measures the share of changed rows among the lowest-scoring 5%. At 20% requested shuffle, Gaussian LANE's ROC-AUC was 51.27% on SST-5 and 55.68% on GoEmotions. Those scores measure recovery of the injected changes. The supplied original labels can also contain annotation errors.

### Historical experiment design and results

The archived full-split local experiments used four epochs, batch size 128, seeds 0–4 and validation macro-F1 checkpoint selection. The capped BERT runs used 128 examples per split, one CPU epoch, batch size 8 and seed 0. The table uses 20% requested training shuffle.

| Experiment | SST-5 accuracy | GoEmotions weighted F1 |
|---|---:|---:|
| Validation-selected TF-IDF linear SVM, mean ± SD | 37.57 ± 1.12 | 50.48 ± 0.46 |
| Capped BERT with ordinary cross-entropy | 24.22 | 21.20 |
| Capped BERT LANE with Gaussian weighting | 22.66 | 18.62 |
| Capped BERT LANE with sigmoid weighting | 25.00 | 15.26 |
| Capped BERT LANE without contrastive loss | 24.22 | 21.20 |
| Full-split bag-of-words, sigmoid minus Gaussian, five paired seeds | −0.28 ± 0.36 | −0.92 ± 0.26 |
| Full-split bag-of-words, removal of contrastive loss, five paired seeds | +0.04 ± 0.42 | +6.06 ± 0.28 |

Published LANE scores at 0%, 20%, and 40% were 58.9 ± 0.4, 53.1 ± 1.6, and 45.7 ± 1.3 for SST-5 accuracy, and 66.5 ± 0.5, 24.3 ± 1.2, and 20.5 ± 0.9 for GoEmotions weighted F1. Local Gaussian weighting beat sigmoid on average. Removing contrastive loss helped weighted F1 on GoEmotions, while capped BERT macro-F1 dropped from 2.42 to 1.98. The final contrastive-ablation CSVs are archived under H:\Lane_cache\results\legacy-assignment. Earlier per-run checkpoints were unavailable when the prior report was finalized.

The archived full-split BERT grid completed zero runs. Exact numerical reproduction still requires matched dataset versions, preprocessing and augmentation, full-split dual-BERT experiments, the reported baselines and ablations, and five runs per condition using the paper settings. See [SETUP.md](SETUP.md) for the current environment and code layout.

## 5. Evidence and reproducibility

| Work completed | Where to find the evidence | Reproducibility status |
|---|---|---|
| Audit of all seven prepared datasets, including the revised Yahoo Answers input | [Detailed dataset analysis](DATASET_ANALYSIS.md) | Rebuilds from the cached splits |
| Classical TF-IDF study, including the six-method comparison and GoEmotions supplement | This report and its archived quantitative evidence below | Saved aggregates, with some early per-run checkpoints unavailable |
| Six-run CNN, RNN, and LSTM CPU pilot | [CPU pilot](CPU_PILOT.md) and this report | Replayed successfully from the documented command |
| Matched CPU classifier and LANE ablation study, 144 runs | [CPU benchmark](CPU_BENCHMARK.md) and `H:\Lane_cache\results\cpu-benchmark\matched.csv` | Runnable script, per-run CSV, and three-seed summaries |
| Full-split local bag-of-words LANE, semantic-noise experiments, and the wheel sensitivity study | Archived quantitative evidence below | Saved aggregates |
| Capped BERT comparison and final contrastive ablations | Archived quantitative evidence below and `H:\Lane_cache\results\legacy-assignment` | Saved aggregate tables and final ablation CSVs |

<details>
<summary>Archived quantitative evidence</summary>

The tables below preserve the detailed historical measurements. Treat them as outputs of the archived pipeline, whose settings and code differ from the current workbench.

## Measured assignment results

| Dataset | Experiment | Data coverage | Completed | Planned |
| --- | --- | --- | --- | --- |
| SST-5 | TF-IDF course classifiers | Full splits | 90 | 90 |
| GoEmotions | TF-IDF course classifiers | Full splits | 90 | 90 |
| SST-5 | Additional TF-IDF classifiers | Full splits | 90 | 90 |
| GoEmotions | Additional TF-IDF classifiers | Full splits | 36 | 90 |
| GoEmotions | Fixed-model TF-IDF supplement | Full splits | 6 | 6 |
| SST-5 | TF-IDF paper-style shuffle | Full splits | 18 | 18 |
| GoEmotions | TF-IDF paper-style shuffle | Full splits | 18 | 18 |
| SST-5 | Bag-of-words comparisons | Full splits | 100 | 100 |
| GoEmotions | Bag-of-words comparisons | Full splits | 100 | 100 |
| GoEmotions | GoEmotions wheel comparisons | Full splits | 15 | 15 |
| SST-5 | BERT pilot | Subset | 3 | 3 |
| GoEmotions | BERT pilot | Subset | 3 | 3 |
| SST-5 | BERT fine-tuning comparisons | Full splits | 0 | 45 |
| GoEmotions | BERT fine-tuning comparisons | Full splits | 0 | 45 |

### TF-IDF classifiers

| Dataset | Noise | Target | Realized | Classifier | Seeds | Accuracy | Macro-F1 | Weighted F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GoEmotions | asymmetric | 10% | 10.0% | Linear SVM | 3 | 55.64 ± 0.13 | 38.07 ± 0.48 | 51.70 ± 0.11 |
| GoEmotions | asymmetric | 10% | 10.0% | Logistic Regression | 3 | 53.50 ± 0.33 | 33.90 ± 0.33 | 49.53 ± 0.35 |
| GoEmotions | asymmetric | 10% | 10.0% | Naive Bayes | 3 | 43.57 ± 0.15 | 14.49 ± 0.06 | 33.48 ± 0.10 |
| GoEmotions | asymmetric | 20% | 20.0% | Linear SVM | 3 | 51.23 ± 1.65 | 34.66 ± 0.10 | 48.04 ± 0.97 |
| GoEmotions | asymmetric | 20% | 20.0% | Logistic Regression | 3 | 49.22 ± 0.40 | 29.97 ± 0.33 | 45.55 ± 0.48 |
| GoEmotions | asymmetric | 20% | 20.0% | Naive Bayes | 3 | 40.83 ± 0.10 | 11.44 ± 0.24 | 30.14 ± 0.09 |
| GoEmotions | asymmetric | 40% | 40.0% | Linear SVM | 3 | 39.56 ± 1.29 | 24.48 ± 0.89 | 37.61 ± 0.67 |
| GoEmotions | asymmetric | 40% | 40.0% | Logistic Regression | 3 | 38.34 ± 0.24 | 20.99 ± 0.69 | 35.53 ± 0.36 |
| GoEmotions | asymmetric | 40% | 40.0% | Naive Bayes | 3 | 34.73 ± 0.81 | 6.98 ± 0.46 | 23.95 ± 0.72 |
| GoEmotions | centroid | 10% | 10.0% | Linear SVM | 3 | 55.83 ± 1.05 | 39.06 ± 0.79 | 52.53 ± 0.44 |
| GoEmotions | centroid | 10% | 10.0% | Logistic Regression | 3 | 54.89 ± 0.05 | 35.19 ± 0.27 | 51.03 ± 0.04 |
| GoEmotions | centroid | 10% | 10.0% | Naive Bayes | 3 | 44.93 ± 0.03 | 16.54 ± 0.03 | 35.67 ± 0.02 |
| GoEmotions | centroid | 20% | 20.0% | Linear SVM | 3 | 54.37 ± 0.49 | 37.90 ± 0.49 | 51.11 ± 0.67 |
| GoEmotions | centroid | 20% | 20.0% | Logistic Regression | 3 | 52.55 ± 0.15 | 33.60 ± 0.43 | 49.14 ± 0.10 |
| GoEmotions | centroid | 20% | 20.0% | Naive Bayes | 3 | 43.41 ± 0.15 | 15.39 ± 0.12 | 34.25 ± 0.05 |
| GoEmotions | centroid | 40% | 40.0% | Linear SVM | 3 | 46.80 ± 0.39 | 32.98 ± 2.07 | 45.63 ± 0.22 |
| GoEmotions | centroid | 40% | 40.0% | Logistic Regression | 3 | 44.88 ± 0.69 | 28.17 ± 0.17 | 43.28 ± 0.43 |
| GoEmotions | centroid | 40% | 40.0% | Naive Bayes | 3 | 38.62 ± 0.36 | 11.24 ± 0.18 | 29.84 ± 0.25 |
| GoEmotions | paper_shuffle | 20% | 17.0% | Linear SVM | 3 | 54.84 ± 0.35 | 36.95 ± 0.26 | 50.48 ± 0.46 |
| GoEmotions | paper_shuffle | 20% | 17.0% | Logistic Regression | 3 | 53.09 ± 0.13 | 32.97 ± 0.54 | 48.49 ± 0.18 |
| GoEmotions | paper_shuffle | 20% | 17.0% | Naive Bayes | 3 | 43.23 ± 0.09 | 13.87 ± 0.17 | 32.90 ± 0.11 |
| GoEmotions | paper_shuffle | 40% | 34.1% | Linear SVM | 3 | 49.89 ± 0.34 | 31.34 ± 1.59 | 44.85 ± 0.53 |
| GoEmotions | paper_shuffle | 40% | 34.1% | Logistic Regression | 3 | 48.78 ± 0.65 | 27.22 ± 0.91 | 43.10 ± 0.71 |
| GoEmotions | paper_shuffle | 40% | 34.1% | Naive Bayes | 3 | 40.67 ± 0.07 | 10.14 ± 0.15 | 29.00 ± 0.16 |
| GoEmotions | symmetric | 0% | 0.0% | Decision Tree | 3 | 44.81 ± 0.00 | 29.39 ± 0.00 | 43.62 ± 0.00 |
| GoEmotions | symmetric | 0% | 0.0% | Linear SVM | 3 | 58.34 ± 0.00 | 41.00 ± 0.00 | 54.41 ± 0.00 |
| GoEmotions | symmetric | 0% | 0.0% | Logistic Regression | 3 | 56.71 ± 0.00 | 37.13 ± 0.00 | 52.75 ± 0.00 |
| GoEmotions | symmetric | 0% | 0.0% | Naive Bayes | 3 | 46.14 ± 0.00 | 17.82 ± 0.00 | 36.90 ± 0.00 |
| GoEmotions | symmetric | 0% | 0.0% | Random Forest | 3 | 54.25 ± 0.00 | 30.79 ± 0.00 | 47.18 ± 0.00 |
| GoEmotions | symmetric | 0% | 0.0% | kNN | 3 | 48.56 ± 0.00 | 26.80 ± 0.00 | 42.48 ± 0.00 |
| GoEmotions | symmetric | 10% | 10.0% | Decision Tree | 3 | 42.28 ± 0.44 | 27.70 ± 0.77 | 41.76 ± 0.33 |
| GoEmotions | symmetric | 10% | 10.0% | Linear SVM | 3 | 57.24 ± 0.16 | 39.76 ± 0.27 | 53.43 ± 0.19 |
| GoEmotions | symmetric | 10% | 10.0% | Logistic Regression | 3 | 55.91 ± 0.09 | 36.81 ± 0.26 | 51.94 ± 0.11 |
| GoEmotions | symmetric | 10% | 10.0% | Naive Bayes | 3 | 45.96 ± 0.20 | 17.97 ± 0.10 | 36.84 ± 0.17 |
| GoEmotions | symmetric | 10% | 10.0% | Random Forest | 3 | 54.18 ± 0.14 | 30.80 ± 0.54 | 47.04 ± 0.25 |
| GoEmotions | symmetric | 10% | 10.0% | kNN | 3 | 48.03 ± 0.18 | 26.89 ± 0.58 | 42.14 ± 0.20 |
| GoEmotions | symmetric | 20% | 20.0% | Decision Tree | 3 | 38.97 ± 0.31 | 24.77 ± 1.03 | 39.06 ± 0.16 |
| GoEmotions | symmetric | 20% | 20.0% | Linear SVM | 3 | 55.70 ± 0.32 | 38.55 ± 0.20 | 52.18 ± 0.48 |
| GoEmotions | symmetric | 20% | 20.0% | Logistic Regression | 3 | 54.82 ± 0.31 | 35.94 ± 0.86 | 50.89 ± 0.32 |
| GoEmotions | symmetric | 20% | 20.0% | Naive Bayes | 3 | 45.77 ± 0.37 | 17.90 ± 0.46 | 36.64 ± 0.43 |
| GoEmotions | symmetric | 20% | 20.0% | Random Forest | 3 | 53.73 ± 0.37 | 30.08 ± 0.63 | 46.58 ± 0.53 |
| GoEmotions | symmetric | 20% | 20.0% | kNN | 3 | 46.62 ± 0.22 | 26.30 ± 0.29 | 41.26 ± 0.13 |
| GoEmotions | symmetric | 40% | 40.0% | Decision Tree | 3 | 48.02 ± 0.72 | 22.13 ± 0.86 | 39.70 ± 0.77 |
| GoEmotions | symmetric | 40% | 40.0% | Linear SVM | 3 | 55.59 ± 0.03 | 34.78 ± 0.91 | 49.66 ± 0.18 |
| GoEmotions | symmetric | 40% | 40.0% | Logistic Regression | 3 | 51.31 ± 0.17 | 33.34 ± 0.09 | 48.02 ± 0.20 |
| GoEmotions | symmetric | 40% | 40.0% | Naive Bayes | 3 | 44.71 ± 0.23 | 17.69 ± 0.43 | 35.91 ± 0.26 |
| GoEmotions | symmetric | 40% | 40.0% | Random Forest | 3 | 52.42 ± 0.28 | 29.11 ± 0.47 | 45.53 ± 0.51 |
| GoEmotions | symmetric | 40% | 40.0% | kNN | 3 | 47.73 ± 0.08 | 25.28 ± 0.30 | 40.94 ± 0.12 |
| SST-5 | asymmetric | 10% | 10.0% | Decision Tree | 3 | 27.90 ± 0.75 | 26.46 ± 0.73 | 27.94 ± 0.72 |
| SST-5 | asymmetric | 10% | 10.0% | Linear SVM | 3 | 39.73 ± 1.32 | 36.26 ± 0.25 | 38.49 ± 0.69 |
| SST-5 | asymmetric | 10% | 10.0% | Logistic Regression | 3 | 39.86 ± 1.16 | 35.94 ± 0.76 | 38.39 ± 0.84 |
| SST-5 | asymmetric | 10% | 10.0% | Naive Bayes | 3 | 39.26 ± 0.55 | 32.24 ± 0.23 | 35.72 ± 0.11 |
| SST-5 | asymmetric | 10% | 10.0% | Random Forest | 3 | 36.14 ± 0.46 | 28.14 ± 0.70 | 31.80 ± 0.47 |
| SST-5 | asymmetric | 10% | 10.0% | kNN | 3 | 34.68 ± 2.62 | 31.67 ± 1.91 | 33.55 ± 2.33 |
| SST-5 | asymmetric | 20% | 20.0% | Decision Tree | 3 | 27.77 ± 1.28 | 26.29 ± 1.05 | 27.85 ± 1.27 |
| SST-5 | asymmetric | 20% | 20.0% | Linear SVM | 3 | 38.07 ± 1.88 | 35.75 ± 1.67 | 37.53 ± 1.70 |
| SST-5 | asymmetric | 20% | 20.0% | Logistic Regression | 3 | 38.64 ± 1.55 | 35.69 ± 1.72 | 37.76 ± 1.64 |
| SST-5 | asymmetric | 20% | 20.0% | Naive Bayes | 3 | 37.63 ± 0.86 | 31.76 ± 0.55 | 34.74 ± 0.76 |
| SST-5 | asymmetric | 20% | 20.0% | Random Forest | 3 | 36.14 ± 0.26 | 28.08 ± 0.86 | 31.71 ± 0.65 |
| SST-5 | asymmetric | 20% | 20.0% | kNN | 3 | 32.81 ± 1.58 | 30.19 ± 0.81 | 31.94 ± 1.15 |
| SST-5 | asymmetric | 40% | 40.0% | Decision Tree | 3 | 26.38 ± 0.66 | 24.59 ± 0.45 | 26.14 ± 0.60 |
| SST-5 | asymmetric | 40% | 40.0% | Linear SVM | 3 | 35.04 ± 0.64 | 31.53 ± 0.46 | 33.72 ± 0.33 |
| SST-5 | asymmetric | 40% | 40.0% | Logistic Regression | 3 | 35.14 ± 0.22 | 31.19 ± 0.80 | 33.56 ± 0.51 |
| SST-5 | asymmetric | 40% | 40.0% | Naive Bayes | 3 | 34.48 ± 0.87 | 27.66 ± 1.29 | 30.73 ± 1.14 |
| SST-5 | asymmetric | 40% | 40.0% | Random Forest | 3 | 32.64 ± 0.54 | 22.89 ± 0.97 | 26.62 ± 0.88 |
| SST-5 | asymmetric | 40% | 40.0% | kNN | 3 | 29.08 ± 1.52 | 25.84 ± 1.33 | 27.72 ± 1.03 |
| SST-5 | ordinal | 10% | 10.0% | Decision Tree | 3 | 27.93 ± 0.87 | 25.43 ± 1.68 | 27.12 ± 1.52 |
| SST-5 | ordinal | 10% | 10.0% | Linear SVM | 3 | 39.13 ± 0.69 | 36.10 ± 0.72 | 38.18 ± 0.61 |
| SST-5 | ordinal | 10% | 10.0% | Logistic Regression | 3 | 39.23 ± 0.47 | 35.76 ± 0.81 | 38.06 ± 0.68 |
| SST-5 | ordinal | 10% | 10.0% | Naive Bayes | 3 | 39.08 ± 1.01 | 32.50 ± 1.11 | 35.96 ± 1.05 |
| SST-5 | ordinal | 10% | 10.0% | Random Forest | 3 | 36.11 ± 0.43 | 28.38 ± 1.14 | 32.07 ± 0.79 |
| SST-5 | ordinal | 10% | 10.0% | kNN | 3 | 34.81 ± 2.69 | 32.12 ± 1.97 | 33.99 ± 2.40 |
| SST-5 | ordinal | 20% | 20.0% | Decision Tree | 3 | 27.18 ± 0.80 | 26.03 ± 1.13 | 27.29 ± 0.90 |
| SST-5 | ordinal | 20% | 20.0% | Linear SVM | 3 | 38.01 ± 1.47 | 35.52 ± 1.58 | 37.35 ± 1.50 |
| SST-5 | ordinal | 20% | 20.0% | Logistic Regression | 3 | 38.10 ± 1.14 | 35.36 ± 1.09 | 37.37 ± 1.15 |
| SST-5 | ordinal | 20% | 20.0% | Naive Bayes | 3 | 37.48 ± 0.95 | 32.24 ± 0.84 | 35.26 ± 0.92 |
| SST-5 | ordinal | 20% | 20.0% | Random Forest | 3 | 35.57 ± 0.75 | 28.96 ± 0.67 | 32.14 ± 0.58 |
| SST-5 | ordinal | 20% | 20.0% | kNN | 3 | 34.46 ± 1.43 | 31.20 ± 0.85 | 33.39 ± 0.84 |
| SST-5 | ordinal | 40% | 40.0% | Decision Tree | 3 | 25.14 ± 1.20 | 24.30 ± 1.41 | 25.32 ± 1.27 |
| SST-5 | ordinal | 40% | 40.0% | Linear SVM | 3 | 34.48 ± 0.79 | 32.03 ± 0.87 | 34.04 ± 0.81 |
| SST-5 | ordinal | 40% | 40.0% | Logistic Regression | 3 | 34.30 ± 0.76 | 31.68 ± 0.81 | 33.81 ± 0.76 |
| SST-5 | ordinal | 40% | 40.0% | Naive Bayes | 3 | 34.66 ± 0.39 | 29.61 ± 0.57 | 32.65 ± 0.36 |
| SST-5 | ordinal | 40% | 40.0% | Random Forest | 3 | 32.41 ± 0.79 | 25.93 ± 0.47 | 29.21 ± 0.58 |
| SST-5 | ordinal | 40% | 40.0% | kNN | 3 | 32.17 ± 1.45 | 27.62 ± 0.94 | 30.45 ± 0.94 |
| SST-5 | paper_shuffle | 20% | 15.7% | Linear SVM | 3 | 37.57 ± 1.12 | 34.53 ± 1.33 | 36.62 ± 1.16 |
| SST-5 | paper_shuffle | 20% | 15.7% | Logistic Regression | 3 | 38.25 ± 0.73 | 34.50 ± 1.09 | 36.90 ± 0.91 |
| SST-5 | paper_shuffle | 20% | 15.7% | Naive Bayes | 3 | 37.39 ± 0.28 | 30.63 ± 0.48 | 34.06 ± 0.38 |
| SST-5 | paper_shuffle | 40% | 31.3% | Linear SVM | 3 | 35.81 ± 0.67 | 32.16 ± 0.64 | 34.47 ± 0.67 |
| SST-5 | paper_shuffle | 40% | 31.3% | Logistic Regression | 3 | 35.94 ± 0.45 | 32.13 ± 0.43 | 34.49 ± 0.45 |
| SST-5 | paper_shuffle | 40% | 31.3% | Naive Bayes | 3 | 34.99 ± 0.67 | 27.80 ± 0.74 | 31.33 ± 0.64 |
| SST-5 | symmetric | 0% | 0.0% | Decision Tree | 3 | 28.46 ± 0.00 | 27.30 ± 0.00 | 28.50 ± 0.00 |
| SST-5 | symmetric | 0% | 0.0% | Linear SVM | 3 | 40.95 ± 0.00 | 37.76 ± 0.00 | 39.80 ± 0.00 |
| SST-5 | symmetric | 0% | 0.0% | Logistic Regression | 3 | 41.90 ± 0.00 | 38.88 ± 0.00 | 40.84 ± 0.00 |
| SST-5 | symmetric | 0% | 0.0% | Naive Bayes | 3 | 39.95 ± 0.00 | 33.71 ± 0.00 | 36.93 ± 0.00 |
| SST-5 | symmetric | 0% | 0.0% | Random Forest | 3 | 36.29 ± 0.00 | 28.76 ± 0.00 | 32.16 ± 0.00 |
| SST-5 | symmetric | 0% | 0.0% | kNN | 3 | 36.70 ± 0.00 | 33.44 ± 0.00 | 35.48 ± 0.00 |
| SST-5 | symmetric | 10% | 10.0% | Decision Tree | 3 | 27.01 ± 0.68 | 25.51 ± 0.96 | 27.01 ± 0.69 |
| SST-5 | symmetric | 10% | 10.0% | Linear SVM | 3 | 38.73 ± 0.70 | 36.12 ± 0.88 | 38.02 ± 0.73 |
| SST-5 | symmetric | 10% | 10.0% | Logistic Regression | 3 | 39.41 ± 0.61 | 34.89 ± 3.27 | 37.47 ± 2.31 |
| SST-5 | symmetric | 10% | 10.0% | Naive Bayes | 3 | 39.13 ± 0.44 | 33.27 ± 0.89 | 36.42 ± 0.77 |
| SST-5 | symmetric | 10% | 10.0% | Random Forest | 3 | 36.62 ± 0.32 | 29.59 ± 1.25 | 32.94 ± 0.88 |
| SST-5 | symmetric | 10% | 10.0% | kNN | 3 | 34.99 ± 3.14 | 31.98 ± 1.77 | 33.91 ± 2.41 |
| SST-5 | symmetric | 20% | 20.0% | Decision Tree | 3 | 25.69 ± 1.17 | 24.51 ± 0.92 | 25.82 ± 1.07 |
| SST-5 | symmetric | 20% | 20.0% | Linear SVM | 3 | 36.97 ± 0.98 | 34.97 ± 1.08 | 36.57 ± 1.05 |
| SST-5 | symmetric | 20% | 20.0% | Logistic Regression | 3 | 37.63 ± 1.34 | 35.18 ± 1.45 | 36.94 ± 1.37 |
| SST-5 | symmetric | 20% | 20.0% | Naive Bayes | 3 | 37.47 ± 0.85 | 32.64 ± 0.71 | 35.42 ± 0.75 |
| SST-5 | symmetric | 20% | 20.0% | Random Forest | 3 | 35.14 ± 1.09 | 29.21 ± 0.98 | 32.15 ± 1.00 |
| SST-5 | symmetric | 20% | 20.0% | kNN | 3 | 34.81 ± 1.03 | 31.45 ± 1.22 | 33.57 ± 0.95 |
| SST-5 | symmetric | 40% | 40.0% | Decision Tree | 3 | 23.74 ± 0.35 | 22.65 ± 0.36 | 24.00 ± 0.38 |
| SST-5 | symmetric | 40% | 40.0% | Linear SVM | 3 | 36.08 ± 0.41 | 31.21 ± 0.77 | 33.89 ± 0.55 |
| SST-5 | symmetric | 40% | 40.0% | Logistic Regression | 3 | 35.25 ± 1.93 | 31.49 ± 0.84 | 33.75 ± 0.99 |
| SST-5 | symmetric | 40% | 40.0% | Naive Bayes | 3 | 33.63 ± 0.18 | 30.12 ± 0.50 | 32.50 ± 0.34 |
| SST-5 | symmetric | 40% | 40.0% | Random Forest | 3 | 33.29 ± 0.64 | 27.91 ± 0.50 | 30.80 ± 0.59 |
| SST-5 | symmetric | 40% | 40.0% | kNN | 3 | 32.29 ± 0.94 | 29.00 ± 1.05 | 31.27 ± 0.96 |

| Dataset | Shuffle target | Validation-selected classifier | Metric | Local | Paper LANE | Gap (pp) |
| --- | --- | --- | --- | --- | --- | --- |
| GoEmotions | 20% | Linear SVM | Weighted F1 | 50.48 ± 0.46 | 24.3 ± 1.2 | +26.18 |
| GoEmotions | 40% | Linear SVM | Weighted F1 | 44.85 ± 0.53 | 20.5 ± 0.9 | +24.35 |
| SST-5 | 20% | Linear SVM | Accuracy | 37.57 ± 1.12 | 53.1 ± 1.6 | -15.53 |
| SST-5 | 40% | Linear SVM | Accuracy | 35.81 ± 0.67 | 45.7 ± 1.3 | -9.89 |

### Fast TF-IDF supplement

| Dataset | Noise | Target | Realized | Classifier | Seeds | Accuracy | Macro-F1 | Weighted F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GoEmotions | asymmetric | 20% | 20.0% | Decision Tree | 1 | 46.23 | 17.06 | 34.53 |
| GoEmotions | asymmetric | 20% | 20.0% | Random Forest | 1 | 49.93 | 27.23 | 43.91 |
| GoEmotions | asymmetric | 20% | 20.0% | kNN | 1 | 45.95 | 23.89 | 39.37 |
| GoEmotions | centroid | 20% | 20.0% | Decision Tree | 1 | 46.56 | 16.77 | 35.43 |
| GoEmotions | centroid | 20% | 20.0% | Random Forest | 1 | 49.76 | 28.42 | 44.63 |
| GoEmotions | centroid | 20% | 20.0% | kNN | 1 | 46.67 | 25.92 | 41.34 |

### Full-split bag-of-words neural experiments

| Dataset | Noise | Target | Realized | Method | Seeds | Accuracy | Macro-F1 | Weighted F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GoEmotions | centroid | 20% | 20.0% | CE baseline | 5 | 49.56 ± 0.21 | 22.69 ± 0.51 | 40.65 ± 0.41 |
| GoEmotions | centroid | 20% | 20.0% | LANE (local adaptation) | 5 | 45.46 ± 0.30 | 13.03 ± 0.72 | 33.93 ± 0.50 |
| GoEmotions | centroid | 20% | 20.0% | LANE + sigmoid weights [idea] | 5 | 44.75 ± 0.21 | 11.54 ± 0.45 | 32.74 ± 0.41 |
| GoEmotions | paper_shuffle | 0% | 0.0% | AUM-drop (simplified) | 5 | 49.46 ± 0.28 | 22.02 ± 0.47 | 40.17 ± 0.42 |
| GoEmotions | paper_shuffle | 0% | 0.0% | CE baseline | 5 | 51.17 ± 0.30 | 25.38 ± 0.28 | 43.18 ± 0.36 |
| GoEmotions | paper_shuffle | 0% | 0.0% | LANE (local adaptation) | 5 | 47.73 ± 0.37 | 15.64 ± 1.05 | 36.65 ± 0.55 |
| GoEmotions | paper_shuffle | 0% | 0.0% | LANE + sigmoid weights [idea] | 5 | 47.07 ± 0.26 | 13.73 ± 0.63 | 35.41 ± 0.43 |
| GoEmotions | paper_shuffle | 0% | 0.0% | LANE without contrastive loss [idea] | 5 | 50.97 ± 0.21 | 24.48 ± 0.33 | 42.69 ± 0.22 |
| GoEmotions | paper_shuffle | 0% | 0.0% | LANE-alm (no weighting) | 5 | 48.62 ± 0.24 | 18.86 ± 0.52 | 38.20 ± 0.30 |
| GoEmotions | paper_shuffle | 0% | 0.0% | LANE-sim (AUM weights) | 5 | 48.93 ± 0.26 | 18.88 ± 0.48 | 38.44 ± 0.31 |
| GoEmotions | paper_shuffle | 20% | 17.0% | AUM-drop (simplified) | 5 | 46.40 ± 0.32 | 17.30 ± 0.45 | 35.85 ± 0.35 |
| GoEmotions | paper_shuffle | 20% | 17.0% | CE baseline | 5 | 48.58 ± 0.22 | 21.16 ± 0.15 | 39.21 ± 0.27 |
| GoEmotions | paper_shuffle | 20% | 17.0% | LANE (local adaptation) | 5 | 44.73 ± 0.29 | 12.37 ± 0.70 | 33.03 ± 0.48 |
| GoEmotions | paper_shuffle | 20% | 17.0% | LANE + sigmoid weights [idea] | 5 | 44.23 ± 0.24 | 11.13 ± 0.44 | 32.11 ± 0.40 |
| GoEmotions | paper_shuffle | 20% | 17.0% | LANE without contrastive loss [idea] | 5 | 48.51 ± 0.36 | 20.34 ± 0.76 | 39.09 ± 0.37 |
| GoEmotions | paper_shuffle | 20% | 17.0% | LANE-alm (no weighting) | 5 | 45.54 ± 0.31 | 15.06 ± 0.64 | 34.38 ± 0.47 |
| GoEmotions | paper_shuffle | 20% | 17.0% | LANE-sim (AUM weights) | 5 | 46.57 ± 0.40 | 15.79 ± 0.73 | 35.38 ± 0.55 |
| GoEmotions | paper_shuffle | 40% | 34.1% | CE baseline | 5 | 44.88 ± 0.05 | 15.63 ± 0.45 | 34.07 ± 0.08 |
| GoEmotions | paper_shuffle | 40% | 34.1% | LANE (local adaptation) | 5 | 40.88 ± 0.07 | 8.57 ± 0.20 | 28.07 ± 0.14 |
| GoEmotions | paper_shuffle | 40% | 34.1% | LANE + sigmoid weights [idea] | 5 | 40.66 ± 0.12 | 8.14 ± 0.19 | 27.71 ± 0.21 |
| SST-5 | ordinal | 20% | 20.0% | CE baseline | 5 | 33.64 ± 0.77 | 25.67 ± 1.21 | 29.58 ± 1.11 |
| SST-5 | ordinal | 20% | 20.0% | LANE (local adaptation) | 5 | 33.28 ± 0.74 | 24.22 ± 1.25 | 28.50 ± 1.13 |
| SST-5 | ordinal | 20% | 20.0% | LANE + sigmoid weights [idea] | 5 | 32.82 ± 1.07 | 23.84 ± 1.74 | 28.08 ± 1.64 |
| SST-5 | paper_shuffle | 0% | 0.0% | AUM-drop (simplified) | 5 | 33.67 ± 1.39 | 25.54 ± 1.28 | 29.44 ± 1.24 |
| SST-5 | paper_shuffle | 0% | 0.0% | CE baseline | 5 | 35.14 ± 0.53 | 27.94 ± 1.29 | 31.51 ± 0.96 |
| SST-5 | paper_shuffle | 0% | 0.0% | LANE (local adaptation) | 5 | 34.61 ± 0.75 | 25.60 ± 0.79 | 29.92 ± 0.82 |
| SST-5 | paper_shuffle | 0% | 0.0% | LANE + sigmoid weights [idea] | 5 | 34.09 ± 0.84 | 25.06 ± 0.78 | 29.35 ± 0.88 |
| SST-5 | paper_shuffle | 0% | 0.0% | LANE without contrastive loss [idea] | 5 | 34.85 ± 0.73 | 26.58 ± 0.76 | 30.70 ± 0.78 |
| SST-5 | paper_shuffle | 0% | 0.0% | LANE-alm (no weighting) | 5 | 35.16 ± 0.84 | 26.84 ± 1.07 | 30.81 ± 1.01 |
| SST-5 | paper_shuffle | 0% | 0.0% | LANE-sim (AUM weights) | 5 | 34.80 ± 0.56 | 25.79 ± 0.44 | 30.12 ± 0.51 |
| SST-5 | paper_shuffle | 20% | 15.8% | AUM-drop (simplified) | 5 | 33.02 ± 1.60 | 22.51 ± 1.55 | 26.84 ± 1.56 |
| SST-5 | paper_shuffle | 20% | 15.8% | CE baseline | 5 | 33.70 ± 0.70 | 25.47 ± 1.19 | 29.29 ± 0.99 |
| SST-5 | paper_shuffle | 20% | 15.8% | LANE (local adaptation) | 5 | 33.42 ± 0.58 | 23.79 ± 0.99 | 28.13 ± 0.91 |
| SST-5 | paper_shuffle | 20% | 15.8% | LANE + sigmoid weights [idea] | 5 | 33.14 ± 0.84 | 23.57 ± 1.08 | 27.87 ± 1.01 |
| SST-5 | paper_shuffle | 20% | 15.8% | LANE without contrastive loss [idea] | 5 | 33.46 ± 0.68 | 24.77 ± 0.62 | 28.94 ± 0.62 |
| SST-5 | paper_shuffle | 20% | 15.8% | LANE-alm (no weighting) | 5 | 33.44 ± 0.77 | 24.26 ± 0.76 | 28.40 ± 0.74 |
| SST-5 | paper_shuffle | 20% | 15.8% | LANE-sim (AUM weights) | 5 | 33.31 ± 0.87 | 24.10 ± 0.87 | 28.37 ± 0.88 |
| SST-5 | paper_shuffle | 40% | 31.3% | CE baseline | 5 | 31.65 ± 0.75 | 21.28 ± 0.68 | 25.54 ± 0.65 |
| SST-5 | paper_shuffle | 40% | 31.3% | LANE (local adaptation) | 5 | 31.33 ± 0.50 | 20.59 ± 0.77 | 24.98 ± 0.75 |
| SST-5 | paper_shuffle | 40% | 31.3% | LANE + sigmoid weights [idea] | 5 | 31.09 ± 0.59 | 20.27 ± 0.84 | 24.66 ± 0.81 |

| Dataset | Noise | Target | Metric | Pairs | Difference (pp) | Wins |
| --- | --- | --- | --- | --- | --- | --- |
| GoEmotions | centroid | 20% | weighted_f1 | 5 | -1.18 ± 0.36 | 0/5 |
| GoEmotions | paper_shuffle | 0% | weighted_f1 | 5 | -1.24 ± 0.37 | 0/5 |
| GoEmotions | paper_shuffle | 20% | weighted_f1 | 5 | -0.92 ± 0.26 | 0/5 |
| GoEmotions | paper_shuffle | 40% | weighted_f1 | 5 | -0.36 ± 0.15 | 0/5 |
| SST-5 | ordinal | 20% | acc | 5 | -0.45 ± 0.45 | 0/5 |
| SST-5 | paper_shuffle | 0% | acc | 5 | -0.52 ± 0.28 | 0/5 |
| SST-5 | paper_shuffle | 20% | acc | 5 | -0.28 ± 0.36 | 1/5 |
| SST-5 | paper_shuffle | 40% | acc | 5 | -0.24 ± 0.29 | 0/5 |

| Dataset | Noise | Target | Metric | Pairs | Difference (pp) | Wins |
| --- | --- | --- | --- | --- | --- | --- |
| GoEmotions | paper_shuffle | 0% | weighted_f1 | 5 | 6.04 ± 0.52 | 5/5 |
| GoEmotions | paper_shuffle | 20% | weighted_f1 | 5 | 6.06 ± 0.28 | 5/5 |
| SST-5 | paper_shuffle | 0% | acc | 5 | 0.24 ± 0.43 | 2/5 |
| SST-5 | paper_shuffle | 20% | acc | 5 | 0.04 ± 0.42 | 2/5 |

| Dataset | Shuffle target | Local method | Metric | Local | Paper LANE | Gap (pp) |
| --- | --- | --- | --- | --- | --- | --- |
| GoEmotions | 0% | LANE (local adaptation) | Weighted F1 | 36.65 ± 0.55 | 66.5 ± 0.5 | -29.85 |
| GoEmotions | 0% | LANE + sigmoid weights [idea] | Weighted F1 | 35.41 ± 0.43 | 66.5 ± 0.5 | -31.09 |
| GoEmotions | 20% | LANE (local adaptation) | Weighted F1 | 33.03 ± 0.48 | 24.3 ± 1.2 | +8.73 |
| GoEmotions | 20% | LANE + sigmoid weights [idea] | Weighted F1 | 32.11 ± 0.40 | 24.3 ± 1.2 | +7.81 |
| GoEmotions | 40% | LANE (local adaptation) | Weighted F1 | 28.07 ± 0.14 | 20.5 ± 0.9 | +7.57 |
| GoEmotions | 40% | LANE + sigmoid weights [idea] | Weighted F1 | 27.71 ± 0.21 | 20.5 ± 0.9 | +7.21 |
| SST-5 | 0% | LANE (local adaptation) | Accuracy | 34.61 ± 0.75 | 58.9 ± 0.4 | -24.29 |
| SST-5 | 0% | LANE + sigmoid weights [idea] | Accuracy | 34.09 ± 0.84 | 58.9 ± 0.4 | -24.81 |
| SST-5 | 20% | LANE (local adaptation) | Accuracy | 33.42 ± 0.58 | 53.1 ± 1.6 | -19.68 |
| SST-5 | 20% | LANE + sigmoid weights [idea] | Accuracy | 33.14 ± 0.84 | 53.1 ± 1.6 | -19.96 |
| SST-5 | 40% | LANE (local adaptation) | Accuracy | 31.33 ± 0.50 | 45.7 ± 1.3 | -14.37 |
| SST-5 | 40% | LANE + sigmoid weights [idea] | Accuracy | 31.09 ± 0.59 | 45.7 ± 1.3 | -14.61 |

| Dataset | Seeds | ALM ROC-AUC (%) | Precision at lowest 5% (%) | Changed weight <0.1 | Unchanged weight <0.1 | Largest test confusions |
| --- | --- | --- | --- | --- | --- | --- |
| GoEmotions | 5 | 61.55 ± 0.35 | 23.86 ± 1.17 | 4.1% | 2.6% | admiration → neutral (1165), approval → neutral (1125), annoyance → neutral (950) |
| SST-5 | 5 | 57.57 ± 1.06 | 19.30 ± 3.29 | 3.8% | 3.1% | very positive → positive (1186), neutral → negative (917), negative → positive (906) |

| Label | Pooled support | Gaussian recall | Sigmoid recall | Gaussian F1 | Sigmoid F1 |
| --- | --- | --- | --- | --- | --- |
| grief | 10 | 0.0% | 0.0% | 0.0% | 0.0% |
| pride | 35 | 0.0% | 0.0% | 0.0% | 0.0% |
| relief | 35 | 0.0% | 0.0% | 0.0% | 0.0% |
| nervousness | 60 | 0.0% | 0.0% | 0.0% | 0.0% |
| embarrassment | 115 | 0.0% | 0.0% | 0.0% | 0.0% |
| remorse | 220 | 1.4% | 0.0% | 2.6% | 0.0% |
| desire | 280 | 0.0% | 0.0% | 0.0% | 0.0% |
| excitement | 285 | 0.0% | 0.0% | 0.0% | 0.0% |

### GoEmotions paper-style wheel sensitivity

| Dataset | Noise | Target | Realized | Method | Seeds | Accuracy | Macro-F1 | Weighted F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GoEmotions | emotion_wheel | 20% | 20.0% | CE baseline | 5 | 49.83 ± 0.12 | 22.79 ± 0.38 | 41.08 ± 0.27 |
| GoEmotions | emotion_wheel | 20% | 20.0% | LANE (local adaptation) | 5 | 45.83 ± 0.47 | 13.68 ± 1.06 | 34.42 ± 0.72 |
| GoEmotions | emotion_wheel | 20% | 20.0% | LANE + sigmoid weights [idea] | 5 | 45.23 ± 0.35 | 12.15 ± 0.67 | 33.34 ± 0.54 |

| Dataset | Noise | Target | Metric | Pairs | Difference (pp) | Wins |
| --- | --- | --- | --- | --- | --- | --- |
| GoEmotions | emotion_wheel | 20% | weighted_f1 | 5 | -1.07 ± 0.32 | 0/5 |

### BERT subset comparison

| Dataset | Noise | Target | Realized | Method | Seeds | Accuracy | Macro-F1 | Weighted F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GoEmotions | paper_shuffle | 20% | 14.1% | CE baseline | 1 | 38.28 | 1.98 | 21.20 |
| GoEmotions | paper_shuffle | 20% | 14.1% | LANE (local adaptation) | 1 | 26.56 | 2.42 | 18.62 |
| GoEmotions | paper_shuffle | 20% | 14.1% | LANE + sigmoid weights [idea] | 1 | 18.75 | 1.88 | 15.26 |
| SST-5 | paper_shuffle | 20% | 13.3% | CE baseline | 1 | 24.22 | 7.80 | 9.75 |
| SST-5 | paper_shuffle | 20% | 13.3% | LANE (local adaptation) | 1 | 22.66 | 8.32 | 10.63 |
| SST-5 | paper_shuffle | 20% | 13.3% | LANE + sigmoid weights [idea] | 1 | 25.00 | 12.65 | 16.23 |

| Dataset | Noise | Target | Metric | Pairs | Difference (pp) | Wins |
| --- | --- | --- | --- | --- | --- | --- |
| GoEmotions | paper_shuffle | 20% | weighted_f1 | 1 | -3.36 | 0/1 |
| SST-5 | paper_shuffle | 20% | acc | 1 | 2.34 | 1/1 |

| Dataset | Shuffle target | Local method | Metric | Local | Paper LANE | Gap (pp) |
| --- | --- | --- | --- | --- | --- | --- |
| GoEmotions | 20% | LANE (local adaptation) | Weighted F1 | 18.62 | 24.3 ± 1.2 | -5.68 |
| GoEmotions | 20% | LANE + sigmoid weights [idea] | Weighted F1 | 15.26 | 24.3 ± 1.2 | -9.04 |
| SST-5 | 20% | LANE (local adaptation) | Accuracy | 22.66 | 53.1 ± 1.6 | -30.44 |
| SST-5 | 20% | LANE + sigmoid weights [idea] | Accuracy | 25.00 | 53.1 ± 1.6 | -28.10 |

| Dataset | Seeds | ALM ROC-AUC (%) | Precision at lowest 5% (%) | Changed weight <0.1 | Unchanged weight <0.1 | Largest test confusions |
| --- | --- | --- | --- | --- | --- | --- |
| GoEmotions | 1 | 62.07 | 33.33 | 5.6% | 0.0% | admiration → neutral (7), neutral → disappointment (5), disapproval → neutral (4) |
| SST-5 | 1 | 54.21 | 0.00 | 0.0% | 1.8% | positive → negative (36), neutral → negative (23), very positive → negative (22) |

</details>
