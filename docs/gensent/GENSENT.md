# GenSent reproduction

The workflow compares the best validation-ranked base classifier, a weighted vote of all 25 classifiers, and the subset chosen by a genetic algorithm. It uses Hama Aziz and Dimililer's classifier pool, including SVM, naïve Bayes, logistic regression, random forests, SGD, and decision trees. [GenSent paper](https://doi.org/10.2339/politeknik.1705902)

## Data

| Dataset | Local input | Paper correspondence |
|---|---|---|
| SemEval 4A, 4B, 4C | `<cache>\datasets\gensent\semeval-2016-{a,b,c}.parquet` | Official 2016 test files in the 2017 release match every published aggregate class count. The official files contain IDs and labels. The preparer joins tweet text from the pinned public mirror by ID. |
| SemEval 2017 English test | `semeval-2017-{a,b,c}.parquet` in the same folder | The official 2017 test sets have different counts and are available as separate inputs. |
| SST-5 | The three existing `sst_5` Parquet files | The total is 11,855. The same five aggregate label counts appear in Table 2, but the neutral, negative, and strongly negative counts are assigned to different labels. The runner uses the cache's documented label order. |
| SST-2 | `sst2-from-sst5.parquet` | A binary sentence-level variant made by excluding neutral SST-5 rows and collapsing both sides of the scale. It has 9,613 examples versus 9,612 in the paper. The cached GLUE SST-2 test partition has hidden labels. |

The SemEval source archives, pinned mirror revision, and dataset manifest are under `<cache>\datasets\gensent` (`<cache>` is `NLP_CACHE_ROOT`). [Official task data](https://alt.qcri.org/semeval2017/task4/index.php?id=data-and-tools) · [Tweet text mirror](https://github.com/def-chuksy/SemEval-2017/tree/c35d120841cc6dc080f65725d2d39d99c08d5033/Data)

The derived SST-2 cohort has 4,650 negative and 4,963 positive examples, matching the aggregate counts of the public sentence-level splits. [Public SST-2 files](https://github.com/clairett/pytorch-sentiment-classification/tree/master/data/SST2)

## Re-run locally

The runner uses pandas, PyArrow, scikit-learn, SciPy, NumPy, and NLTK with its English stopwords corpus. The input must contain `text` and ordered `label` columns. Use numeric labels for the ordinal error metrics.

The local runs used pandas 2.2.3, PyArrow 25.0.1, scikit-learn 1.6.1, NLTK 3.9.1, SciPy 1.15.3, and NumPy 2.1.3. You can also open the prepared Parquet files in the workbench with **Upload your own**.

```powershell
$python = 'python'
$cache = $env:NLP_CACHE_ROOT
& $python scripts/prepare_gensent_data.py --datasets "$cache\datasets"
& $python scripts/run_gensent.py --dataset semeval-2016-a `
  --input "$cache\datasets\gensent\semeval-2016-a.parquet" `
  --split table --population 24 --generations 30 --train-cap 2000 `
  --output "$cache\results\gensent\semeval-2016-a-table-light.json"
```

Omit the population, generation, and training-cap arguments for the full run. It uses all training rows, 100 chromosomes, and 1,000 generations. Use `--split text` for the paper's stated 50/20/30 split or `--split table` for the approximate 56/14/30 proportions implied by Table 2. Both apply seeded stratified splitting to the local input cohort.

For SST-5, pass all three cached Parquet files as inputs so the runner can assemble the sentence-level cohort before repartitioning.

```powershell
& $python scripts/run_gensent.py --dataset sst5 `
  --input "$cache\datasets\sst_5\train.parquet" "$cache\datasets\sst_5\validation.parquet" "$cache\datasets\sst_5\test.parquet" `
  --split table --output "$cache\results\gensent\sst5-table-full.json"
```

## Reproduction choices

- The experiment uses one-point crossover at 0.5, per-bit random replacement at 0.1, and 10% elitism. Tournament selection follows Section 4.3. The `--selection fitness-proportional` option samples with the probabilities implied by the accept/reject procedure in Section 3.7.
- Validation accuracy weights the votes by default, following Section 3.6. Section 3.7 also mentions training accuracy, available with `--weights training`. Validation accuracy selects both the strongest base classifier and the genetic ensemble.
- Features are binary word presence, unigram TF-IDF, and bigram counts. The paper mentions POS tagging and sentiment lexicons in its framework description. Table 1 specifies only the three vector features for the classifier pool. The vocabulary and IDF are fitted on training text, and oversampling runs only on training rows. The paper does not enumerate its full stopword edits. This run explicitly retains common negation and sentiment words. Table 1 specifies an estimator count for the two decision trees, which use single entropy trees with the specified depths here.
- The runner reports accuracy, per-class aggregate metrics, positive/negative F1, ordinal MAE, confusion matrices, and exact text or tweet-ID overlap against training and validation. The paper-style row-level split can place repeated tweets in different partitions. Scores for these local splits should be read alongside the overlap counts.

Local run settings, test metrics, model selections, and SHA-256 input fingerprints are saved as compact JSON. The published scores refer to the authors' benchmark splits and configuration. Exact split assignments, seeds, and the original implementation are needed to verify numerical reproduction.

The full runs use the CPU because the nine scikit-learn SVCs use LIBSVM. In a separate synthetic test with 25 classifiers, 2,889 validation rows, five classes, and 100 batches of 100 chromosomes, voting took 1.00 seconds on CPU and 1.09 seconds on the GTX 1050 Ti. The fitness counts agreed for every chromosome. [scikit-learn SVC](https://scikit-learn.org/1.7/modules/generated/sklearn.svm.SVC.html)

## Completed local experiments

The lightweight and full runs completed on all five cohorts. The table shows held-out test accuracy.

| Dataset | Lightweight GenSent | Full best base | Full ensemble | Full GenSent | Paper GenSent |
|---|---:|---:|---:|---:|---:|
| SemEval 4A | 60.17% | 64.82% | 65.37% | 65.90% | 76.40% |
| SemEval 4B | 85.60% | 87.71% | 88.12% | 87.93% | 94.30% |
| SemEval 4C | 59.62% | 63.03% | 61.82% | 62.03% | 85.51% |
| SST-2 (derived) | 76.78% | 79.24% | 78.61% | 79.10% | 92.60% |
| SST-5 | 35.08% | 39.07% | 38.22% | 39.01% | 62.94% |

GenSent led the local full-run baselines on 4A. A baseline led on each of the other four cohorts. The 50/20/30 sensitivity run on SST-5 reached 37.81% with full GenSent versus 39.01% with the main split. The comparison used one seed.

The full runs were repeated on a second machine with seed 42 and gave the same test accuracies.

## Detailed results of the full runs

Test set, %, seed 42. Each cell: best base / all 25 / GenSent.

| Dataset | Accuracy | Macro F1 | Weighted F1 | Team size |
|---|---|---|---|---:|
| SemEval 4A | 64.82 / 65.37 / 65.90 | 61.31 / 61.74 / 61.96 | 64.54 / 65.05 / 65.42 | 10 |
| SemEval 4B | 87.71 / 88.12 / 87.93 | 80.83 / 81.91 / 80.89 | 87.22 / 87.81 / 87.35 | 4 |
| SemEval 4C | 63.03 / 61.82 / 62.03 | 35.97 / 38.00 / 35.71 | 61.61 / 60.88 / 60.82 | 8 |
| SST-2 (derived) | 79.24 / 78.61 / 79.10 | 79.22 / 78.61 / 79.09 | 79.24 / 78.62 / 79.10 | 8 |
| SST-5 | 39.07 / 38.22 / 39.01 | 36.71 / 36.96 / 37.42 | 38.31 / 37.91 / 38.61 | 7 |
