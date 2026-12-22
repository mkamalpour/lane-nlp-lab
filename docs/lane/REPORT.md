# Learning with noisy labels on SST-5 and GoEmotions

This project asks whether LANE’s label-aware weighting helps text classifiers recover from corrupted training labels. The local study uses SST-5 for sentiment and single-label GoEmotions for emotion classification. It includes a three-seed GPU comparison on SST-5 and an earlier full-split GPU comparison. [Published LANE paper](https://openreview.net/pdf?id=PuayLKdrFz)

## Study scope

The paper evaluates Label-Aware Noise Elimination across ten datasets. It tests original training labels and seeded label shuffling, compares against noise-robust baselines, and uses synonym replacement, SwitchOut, and backtranslation to create positive views for contrastive training. The local study audits seven prepared datasets and runs classification experiments on two of them. The CPU runs cover sparse classifiers and lightweight LANE ablations. The GTX 1050 Ti runs cover sampled neural baselines and matched SST-5 BERT comparisons. [Paper protocol](https://www.cs.uic.edu/~cornelia/papers/2026_LANE_ICLR.pdf#page=6)

The local grids report accuracy, macro-F1, and weighted F1 on held-out data. Accuracy is the primary SST-5 metric and weighted F1 is the primary GoEmotions metric. Macro-F1 helps expose weak results on rare emotions. The BERT trials used the same pretrained tokenizer and fixed held-out splits, with identical training rows and labels within each paired comparison. The appendix specifies sample sizes, seeds, training budgets, and model settings. [Benchmark methods](BENCHMARK_RESULTS.md#data-and-comparisons)

## What the experiments found

The three-epoch SST-5 comparison gives the primary evidence for the local BERT configuration. Longer training improved both models in the directly comparable seed-0 run, and LANE closed most of the earlier gap on the same training sample. Cross-entropy still led on accuracy on all three seeds. The earlier full-split run provides a separate check with more training examples and one epoch. [Paired scores and resource measurements](BENCHMARK_RESULTS.md#three-seed-sst-5-comparison)

For classical classification, logistic regression led SST-5 on accuracy at 20% requested noise, while linear SVM led GoEmotions on weighted F1. The classical models used full training splits and the neural baselines shared smaller stratified samples, so their score gaps reflect training budget as well as model choice. The older two-thread CPU CNN remains the faster measured CNN execution on this machine. [Current baseline tables](BENCHMARK_RESULTS.md#baseline-results)

## What the local LANE comparison tests

The method starts with the margin between the assigned label’s logit and the strongest competing logit. For negative margins, the local implementation divides by the auxiliary model’s probability for the competitor, subject to a probability floor. It tracks the adjusted margin per training example and uses Gaussian weights to reduce the cross-entropy contribution of low-margin examples. The local BERT+LANE run also uses an auxiliary classifier and label-aware contrastive loss.

The experiments preserve the prepared validation and test splits. Seeded shuffling changes training labels only, and the score files distinguish the requested rate from the fraction of labels that actually changed. Synthetic-noise precision and ROC-AUC use that observed change mask as ground truth. These diagnostics cannot establish whether an original annotation is correct. [Dataset inventory](DATASET_ANALYSIS.md) · [Benchmark protocol](BENCHMARK_RESULTS.md#data-and-comparisons)

## What remains unverified

The local runs establish that the core method trains on the GTX 1050 Ti and show how it compares with cross-entropy under the documented settings. The paper's reported advantage did not appear in the local SST-5 comparisons. The exact paper dataset revisions, training augmentations, broader noise-robust baseline suite, and multi-seed full-split BERT grid were outside the completed study. The three-seed run varies initialization and label corruption on a single sampled training split. GoEmotions has no full-split GPU BERT comparison in this study.

## Report packet

| Document | What it contains |
|---|---|
| [Benchmark results](BENCHMARK_RESULTS.md) | Numerical appendix with methods, per-seed BERT results, CPU ablations, timing, memory, and evidence provenance |
| [Dataset analysis](DATASET_ANALYSIS.md) | Split sizes, labels, text lengths, and quality checks for all seven cached datasets |
| [Setup and replay](../SETUP.md) | Windows environments, cache layout, and commands for reproducing the current benchmarks |
