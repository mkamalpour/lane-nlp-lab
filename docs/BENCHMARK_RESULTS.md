# Benchmark results and evidence

This benchmark records the full-split TF-IDF runs, CUDA neural baselines, and SST-5 BERT and BERT+LANE comparison. The tables include the training budget and device measurements needed to interpret each result.

## Data and comparisons

| Dataset | Cached source | Train | Validation | Test |
|---|---|---:|---:|---:|
| SST-5 | `SetFit/sst5` | 8,544 | 1,101 | 2,210 |
| GoEmotions | `google-research-datasets/go_emotions`, single-label subset | 36,308 | 4,548 | 4,590 |

Both use the prepared splits under `H:\Lane_cache\datasets`. The source IDs come from the cache manifests. The exact revisions used by the paper were unverified. For data quality and class counts, see [Dataset analysis](DATASET_ANALYSIS.md).

Paper-style corruption selects a seeded subset of training rows and permutes its labels. Validation and test labels stay as supplied. Both baseline grids use seeds 0–2 at 0%, 20%, and 40% requested noise. Each model within a dataset, seed, and noise condition sees the same rows and corrupted labels. On the full classical splits the realized rates averaged 15.67% and 31.27% on SST-5, and 17.03% and 34.12% on GoEmotions, at the two nonzero targets.

- **Classical models** fit TF-IDF on the full training split using word unigrams and bigrams, sublinear term frequency, and a 50,000-feature cap. Logistic regression, multinomial Naive Bayes, and linear SVM use fixed settings. The CPU run uses two threads.
- **Neural baselines** share one stratified 4,096-row training sample per dataset, sampled with split seed 0. They use a training-only vocabulary of up to 8,000 tokens, a 48-token limit, a batch size of 64, and three epochs. The checkpoint with the highest validation macro-F1 is evaluated on the full test split.
- **BERT comparison** uses the cached `google-bert/bert-base-uncased` tokenizer and weights, a 48-token limit, one epoch, seed 0, and a learning rate of 3e-5. Both variants fine-tune the top two BERT layers with Gaussian ALM weighting, auxiliary classification, and contrastive loss enabled in the LANE variant. The 2,048-row and full-split comparisons use batch size 16 and FP32. Inputs are unaugmented. The paper's synonym replacement, SwitchOut, and backtranslation are outside this run. [Published LANE paper](https://openreview.net/pdf?id=PuayLKdrFz)

## Baseline results

Each entry is the mean ± sample standard deviation over three seeds. Classification metrics are in percent. Fit and evaluation time is in seconds, with shared feature preparation recorded separately in the CSV. Classical models use full training splits and neural models share the smaller stratified samples.

| Dataset | Model | Train | Noise | Accuracy | Macro-F1 | Weighted F1 | Seconds |
|---|---|---:|---:|---:|---:|---:|---:|
| SST-5 | Logistic regression | 8544 | 0% | 40.50 ± 0.00 | 33.05 ± 0.00 | 36.59 ± 0.00 | 1.50 ± 0.04 |
| SST-5 | Logistic regression | 8544 | 20% | 38.70 ± 0.54 | 30.58 ± 0.34 | 34.41 ± 0.43 | 1.28 ± 0.12 |
| SST-5 | Logistic regression | 8544 | 40% | 36.95 ± 0.72 | 28.13 ± 0.36 | 32.04 ± 0.48 | 1.29 ± 0.19 |
| SST-5 | Naive Bayes | 8544 | 0% | 39.37 ± 0.00 | 21.90 ± 0.00 | 28.02 ± 0.00 | 0.02 ± 0.00 |
| SST-5 | Naive Bayes | 8544 | 20% | 37.65 ± 0.48 | 20.51 ± 0.26 | 26.47 ± 0.34 | 0.02 ± 0.00 |
| SST-5 | Naive Bayes | 8544 | 40% | 35.60 ± 0.86 | 19.17 ± 0.54 | 24.79 ± 0.66 | 0.02 ± 0.00 |
| SST-5 | Linear SVM | 8544 | 0% | 39.73 ± 0.00 | 37.06 ± 0.00 | 38.95 ± 0.00 | 0.12 ± 0.00 |
| SST-5 | Linear SVM | 8544 | 20% | 37.27 ± 0.80 | 34.80 ± 0.79 | 36.62 ± 0.77 | 0.13 ± 0.01 |
| SST-5 | Linear SVM | 8544 | 40% | 34.52 ± 0.49 | 31.81 ± 0.47 | 33.77 ± 0.51 | 0.13 ± 0.01 |
| SST-5 | CNN | 4096 | 0% | 31.25 ± 1.16 | 20.69 ± 0.78 | 24.80 ± 0.83 | 25.15 ± 0.87 |
| SST-5 | CNN | 4096 | 20% | 28.39 ± 2.01 | 19.97 ± 2.28 | 23.05 ± 0.80 | 24.67 ± 0.16 |
| SST-5 | CNN | 4096 | 40% | 28.70 ± 0.86 | 17.34 ± 2.98 | 21.41 ± 2.50 | 24.78 ± 0.16 |
| SST-5 | RNN | 4096 | 0% | 27.19 ± 0.76 | 14.33 ± 0.59 | 18.40 ± 0.78 | 2.51 ± 0.16 |
| SST-5 | RNN | 4096 | 20% | 27.42 ± 1.27 | 14.66 ± 0.83 | 18.92 ± 1.12 | 2.69 ± 0.48 |
| SST-5 | RNN | 4096 | 40% | 27.09 ± 2.42 | 13.91 ± 1.99 | 17.86 ± 2.87 | 2.52 ± 0.13 |
| SST-5 | LSTM | 4096 | 0% | 30.45 ± 3.06 | 16.26 ± 2.17 | 20.77 ± 2.79 | 2.84 ± 0.09 |
| SST-5 | LSTM | 4096 | 20% | 27.45 ± 3.53 | 13.63 ± 2.81 | 17.46 ± 4.03 | 3.00 ± 0.18 |
| SST-5 | LSTM | 4096 | 40% | 26.67 ± 3.32 | 12.52 ± 4.39 | 15.92 ± 6.35 | 2.92 ± 0.19 |
| GoEmotions | Logistic regression | 36308 | 0% | 54.25 ± 0.00 | 30.52 ± 0.00 | 47.71 ± 0.00 | 21.53 ± 0.90 |
| GoEmotions | Logistic regression | 36308 | 20% | 51.02 ± 0.20 | 25.53 ± 0.35 | 43.37 ± 0.28 | 26.29 ± 2.20 |
| GoEmotions | Logistic regression | 36308 | 40% | 47.11 ± 0.12 | 20.20 ± 0.25 | 38.18 ± 0.12 | 27.42 ± 7.56 |
| GoEmotions | Naive Bayes | 36308 | 0% | 38.02 ± 0.00 | 5.20 ± 0.00 | 23.51 ± 0.00 | 0.06 ± 0.01 |
| GoEmotions | Naive Bayes | 36308 | 20% | 36.54 ± 0.03 | 3.63 ± 0.07 | 21.09 ± 0.07 | 0.07 ± 0.03 |
| GoEmotions | Naive Bayes | 36308 | 40% | 35.52 ± 0.07 | 2.46 ± 0.07 | 19.20 ± 0.13 | 0.05 ± 0.01 |
| GoEmotions | Linear SVM | 36308 | 0% | 56.38 ± 0.00 | 40.19 ± 0.00 | 53.30 ± 0.00 | 1.77 ± 0.21 |
| GoEmotions | Linear SVM | 36308 | 20% | 51.57 ± 0.44 | 35.39 ± 1.38 | 48.16 ± 0.58 | 3.16 ± 1.33 |
| GoEmotions | Linear SVM | 36308 | 40% | 45.57 ± 0.47 | 28.37 ± 2.53 | 41.78 ± 0.58 | 2.38 ± 0.23 |
| GoEmotions | CNN | 4096 | 0% | 39.96 ± 2.31 | 7.88 ± 1.43 | 26.94 ± 1.84 | 25.03 ± 0.04 |
| GoEmotions | CNN | 4096 | 20% | 39.16 ± 1.38 | 6.87 ± 1.13 | 25.40 ± 1.58 | 24.92 ± 0.16 |
| GoEmotions | CNN | 4096 | 40% | 37.10 ± 0.59 | 4.51 ± 0.34 | 22.11 ± 0.69 | 24.92 ± 0.20 |
| GoEmotions | RNN | 4096 | 0% | 35.41 ± 0.19 | 2.40 ± 0.27 | 19.02 ± 0.40 | 2.60 ± 0.08 |
| GoEmotions | RNN | 4096 | 20% | 34.99 ± 0.00 | 1.85 ± 0.00 | 18.14 ± 0.00 | 2.44 ± 0.16 |
| GoEmotions | RNN | 4096 | 40% | 34.99 ± 0.00 | 1.85 ± 0.00 | 18.14 ± 0.00 | 2.67 ± 0.19 |
| GoEmotions | LSTM | 4096 | 0% | 34.99 ± 0.00 | 1.85 ± 0.00 | 18.14 ± 0.00 | 3.00 ± 0.05 |
| GoEmotions | LSTM | 4096 | 20% | 34.99 ± 0.00 | 1.85 ± 0.00 | 18.14 ± 0.00 | 2.73 ± 0.16 |
| GoEmotions | LSTM | 4096 | 40% | 34.99 ± 0.00 | 1.85 ± 0.00 | 18.14 ± 0.00 | 2.85 ± 0.10 |

At 20% requested noise, GoEmotions RNN and LSTM matched the accuracy and F1 scores of a classifier that predicts neutral for every test example.


The earlier validation-tuned CPU linear SVM reached **50.48 ± 0.46% weighted F1** on GoEmotions at 20% requested shuffle and **44.85 ± 0.53%** at 40%. Those are the stronger recorded GoEmotions SVM scores. The table gives the newer fixed-settings runs, which use a common protocol across all three classical classifiers. The tuned results are in the historical assignment tables at `0b61132:docs/REPORT.md`.

The CUDA suite peaked at 79.47 MiB of PyTorch allocations. RNN and LSTM took around 2.4–3.0 seconds per model at the 20% condition. CNN took around 25 seconds on CUDA, compared with about 3.8 seconds on SST-5 and 4.6 seconds on GoEmotions in the earlier two-thread CPU benchmark across noise conditions. Those benchmarks used the same CNN architecture and training sample size, with different PyTorch builds. The earlier run is recorded in the evidence table below.

## Three-seed SST-5 comparison

The follow-up fixed the stratified 2,048-row training sample and used all 1,101 validation and 2,210 test examples. Both models used the same training rows and corruption mask within each seed. Seeds 0–2 varied initialization and training-label corruption at 20% requested noise. Each run trained for three epochs, selected its checkpoint by validation macro-F1, and evaluated that checkpoint on test. Batch size 16, FP32, the top two trainable BERT layers, the 48-token limit, and unaugmented inputs matched the earlier 2,048-row run.

| Seed | Realized noise | Cross-entropy accuracy | LANE accuracy | LANE minus cross-entropy (pp) |
|---:|---:|---:|---:|---:|
| 0 | 16.02% | 44.71% | 43.57% | −1.13 |
| 1 | 15.53% | 45.84% | 44.93% | −0.90 |
| 2 | 15.53% | 45.70% | 43.57% | −2.13 |

| Model | Accuracy | Macro-F1 | Weighted F1 | Noise ROC-AUC | Lowest 5% precision | Seconds | Peak reserved MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| BERT cross-entropy | 45.41 ± 0.62% | 36.77 ± 1.13% | 40.87 ± 0.60% | 72.10 ± 0.55% | 66.67 ± 4.27% | 112.91 ± 8.12 | 736 |
| BERT+LANE | 44.03 ± 0.78% | 29.75 ± 0.22% | 35.52 ± 0.24% | 63.10 ± 1.38% | 24.84 ± 4.93% | 169.65 ± 0.12 | 1,432 |

Values are mean ± sample standard deviation over three seeds, with maximum reserved VRAM. Cross-entropy led on accuracy on all three seeds. The paired LANE-minus-cross-entropy difference was **−1.39 ± 0.65 percentage points**. Cross-entropy's ordinary margins also ranked the synthetic changes better on average. These seeds share the same training sample, so the variation reflects this sample and corruption protocol.

For seed 0, the three-epoch training schedule raised LANE accuracy from 29.77% to 43.57%. The paired gap narrowed from 8.05 to 1.13 points. All six GPU runs completed sequentially in approximately 14.1 minutes of measured model time. The three-epoch comparison covers a smaller training split than the full-split one-epoch experiment below.

## SST-5 BERT and LANE

| Train rows | Test rows | Model | Accuracy | Macro-F1 | Weighted F1 | Seconds | Peak reserved MiB |
|---:|---:|---|---:|---:|---:|---:|---:|
| 128 | 128 | BERT cross-entropy | 29.69% | 20.47% | 24.54% | 14.7 | 722 |
| 128 | 128 | BERT+LANE | 23.44% | 9.09% | 10.26% | 8.9 | 1,440 |
| 2,048 | 2,210 | BERT cross-entropy | 37.83% | 23.08% | 28.65% | 49.8 | 736 |
| 2,048 | 2,210 | BERT+LANE | 29.77% | 15.45% | 19.79% | 68.3 | 1,432 |
| 8,544 | 2,210 | BERT cross-entropy | 48.51% | 38.86% | 43.05% | 116.6 | 736 |
| 8,544 | 2,210 | BERT+LANE | 46.88% | 33.38% | 39.02% | 201.2 | 1,432 |

The 128-row hardware check used mixed precision, batch size 2, and 128 rows in each held-out split. The realized noise was 10.94% in that check, 16.02% in the 2,048-row run, and 15.44% in the full-split run. Increasing the training split from 2,048 to 8,544 raised test accuracy by 10.68 points for cross-entropy and 17.10 points for LANE. The full-split accuracy gap was 1.63 points in favor of cross-entropy, down from 8.05 points on the smaller split. The comparison uses one seed, and the training sizes produce different selected rows and shuffle masks.

On the full split, ordinary margins had 70.0% ROC-AUC for ranking injected label changes and 63.0% precision among the lowest-scoring 5%. LANE margins had 64.3% ROC-AUC and 37.5% precision on the same labels. These diagnostics refer to synthetic changes. The results characterize this single-epoch, partial-fine-tuning setting.

The paper reports **53.1 ± 1.6% SST-5 accuracy** for LANE at 20% requested noise. The local full-split LANE run scored **46.88%**, a difference of **6.22 percentage points** from the published mean. The local result is one seed using partial fine-tuning and unaugmented inputs. The gap measures the difference between the two recorded settings. [Published Table 3](https://www.cs.uic.edu/~cornelia/papers/2026_LANE_ICLR.pdf#page=8)

## Mean-embedding ablations

The CPU grid ran 144 configurations on two threads. Each dataset uses a stratified sample of 4,096 training rows, full validation and test splits, three epochs, and seeds 0–2. The model conditions at each seed share the same training rows and corruption mask. The mean-embedding variants share the same token inputs and encoder design.

| Condition | Margin tracking | Main cross-entropy | Other losses |
|---|---|---|---|
| Cross-entropy | Ordinary margin | Unit weight | Main classifier only |
| Gaussian LANE | Label-aware margin | Gaussian weights | Auxiliary CE and contrastive loss |
| LANE without semantic margins | Ordinary margin | Gaussian weights | Auxiliary CE and contrastive loss |
| LANE without margin weighting | Label-aware margin | Unit weight | Auxiliary CE and contrastive loss |

The following paired differences are Gaussian LANE minus matched cross-entropy, in percentage points. Values are mean ± sample standard deviation over three seeds.

| Dataset and primary metric | 0% requested shuffle | 20% | 40% |
|---|---:|---:|---:|
| SST-5 accuracy | −1.19 ± 0.19 | −0.53 ± 0.54 | −0.18 ± 1.53 |
| GoEmotions weighted F1 | −0.43 ± 0.38 | +0.26 ± 0.82 | +0.09 ± 0.49 |

At 20% requested noise, Gaussian LANE ranked changed labels at 51.27% ROC-AUC on SST-5 and 55.68% on GoEmotions. Precision among the lowest-scoring 5% was 15.85% and 23.53%, respectively, versus realized corruption rates of 15.62% and 17.15%. The ranking uses the known synthetic changes as ground truth.

## Earlier loss and corruption experiments

The earlier full-split mean-embedding runs covered five seeds. The changes below are in percentage points at 20% requested paper shuffle.

| Comparison | SST-5 accuracy | GoEmotions weighted F1 |
|---|---:|---:|
| Sigmoid minus Gaussian weighting | −0.28 ± 0.36 | −0.92 ± 0.26 |
| Removing contrastive loss | +0.04 ± 0.42 | +6.06 ± 0.28 |

The five-seed GoEmotions emotion-wheel condition changed 20% of labels. Cross-entropy reached 41.08% weighted F1, Gaussian LANE reached 34.42%, and sigmoid LANE reached 33.34%. This condition tests a different corruption mechanism from the label shuffle.

## Hardware and evidence

The PC ran CUDA PyTorch 2.5.1+cu121 on an NVIDIA GTX 1050 Ti with 4 GB of VRAM and driver 546.17. CUDA matrix multiplication and backpropagation passed. The experiment environment uses Transformers 4.57.6, datasets 2.21.0, and scikit-learn 1.9.1. The classical environment uses CPU PyTorch 2.15.0 and scikit-learn 1.9.1. GPU jobs ran sequentially. BERT memory measurements are PyTorch allocator peaks for the run, and Windows and other processes use additional VRAM.

| Evidence under `H:\Lane_cache\results` | Completed runs |
|---|---:|
| `cpu-benchmark\matched.csv` | 144 matched CPU runs |
| `cpu-benchmark\classical-full-20261211.csv` | 54 |
| `cpu-benchmark\neural-gpu-4096-20261211.csv` | 54 |
| `sst5-gpu-pair-smoke-20261211.jsonl` | 2 |
| `sst5-gpu-pair-2048-20261211.jsonl` | 2 |
| `sst5-gpu-pair-full-20261211.jsonl` | 2 |
| `sst5-gpu-paired-3epoch-seed-{0,1,2}-20261211.jsonl` | 6 |
| `cpu-benchmark\matched-8000-20261211.csv` | 144 supplementary CPU runs |

See [Setup and replay](SETUP.md) for executable commands. Per-run evidence includes the split sizes, seeds, realized noise, accuracy, macro-F1, and weighted F1. GPU runs also record peak memory. Datasets, weights, environments, and generated scores live in the cache.

## Historical evidence

- The six-run CPU CNN/RNN/LSTM pilot was a hardware and pipeline check. Use the three-seed GPU baseline table for the neural score comparison and the CPU CNN timing above for device selection.
- The archived capped CPU BERT experiments used 128 examples per split, one epoch, batch size 8, and seed 0. They establish that the earlier CPU pipeline ran. The full-split GPU pair and three-seed GPU comparison above provide the current BERT evidence.
- The matched CPU grid also contains classical and CNN controls trained on the same 4,096 examples as the mean-embedding models. These controls answer the equal-training-budget question. The main baseline table uses the newer full-split classical results.
- The original CPU pilot recipe and expanded historical tables are preserved at Git revision `0b61132` in `docs/CPU_PILOT.md`, `docs/CPU_BENCHMARK.md`, and `docs/REPORT.md`. The available assignment exports remain in `H:\Lane_cache\results\legacy-assignment`. The current appendix can be read independently of those archives.
