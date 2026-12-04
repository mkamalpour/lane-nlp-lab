# LANE reproduction on SST-5 and GoEmotions

**University of Mazandaran NLP course · Dr. Meisam Rostaei · December 4, 2026**

This project reproduced core parts of LANE on two datasets and tested sigmoid weighting as an extension. It completed full-split TF-IDF and bag-of-words comparisons, capped BERT experiments, and an eight-slide presentation. The [full evidence appendix](LANE_ASSIGNMENT_EVIDENCE.md) preserves the complete protocol, result tables, plots, diagnostics, and paper-to-code mapping. The [assignment-folder appendix](G:/arshad/NLP/Assignment/LANE_ASSIGNMENT_EVIDENCE.md) is also accessible from the cache copy.

## Paper and local method

The paper benchmarks ten datasets using two BERT-base encoders. LANE compares the score of the supplied label with the strongest competing label, adjusts negative margins using an auxiliary label distribution, and averages them over training to obtain the average label-aware margin (ALM). A Gaussian weight reduces the cross-entropy contribution of examples far below the negative-ALM threshold. The main classifier also uses label-aware supervised contrastive loss. The paper tests original labels, 20% and 40% label shuffle, and semantic corruption. [ICLR paper](https://www.cs.uic.edu/~cornelia/papers/2026_LANE_ICLR.pdf)

| Dataset | Labels | Train / validation / test | Primary metric |
|---|---|---|---|
| SST-5 | Five ordered sentiment classes | 8,544 / 1,101 / 2,210 | Accuracy |
| GoEmotions | 27 emotions plus neutral, single-label subset | 36,308 / 4,548 / 4,590 | Weighted F1 |

Local corruption changes training labels only. The requested shuffle rate can exceed the fraction that actually changes because some labels return to the same class. The full-split neural runs used a bag-of-words encoder and five paired seeds. Local BERT uses the uncased BERT-base snapshot, with a different augmentation and training budget from the paper.

## Work completed

| Work | Coverage |
|---|---|
| Dataset and paper inspection | Verified both archives and splits, mapped paper methods and tables to the lab |
| Historical BERT pilot | 30 capped SST-5 runs |
| TF-IDF baselines | 342 full-split runs across both datasets, plus six fixed-model GoEmotions supplemental runs |
| Full-split neural comparison | 200 bag-of-words runs across both datasets, including Gaussian and sigmoid weighting, ablations and weight diagnostics |
| Semantic noise | SST-5 ordinal and GoEmotions centroid conditions in the main comparisons, plus 15 GoEmotions wheel runs |
| Matched BERT follow-up | Six capped comparison runs and two final contrastive ablations across both datasets |
| Deliverables | Report, full evidence appendix, and eight-slide presentation |

## Key results

Results are percentages. Deltas are percentage points relative to local Gaussian LANE. The table uses 20% requested training shuffle unless indicated.

| Experiment | SST-5 accuracy | GoEmotions weighted F1 |
|---|---:|---:|
| Validation-selected TF-IDF linear SVM, mean ± SD | 37.57 ± 1.12 | 50.48 ± 0.46 |
| Capped BERT with ordinary cross-entropy | 24.22 | 21.20 |
| Capped BERT LANE with Gaussian weighting | 22.66 | 18.62 |
| Capped BERT LANE with sigmoid weighting | 25.00 | 15.26 |
| Capped BERT LANE without contrastive loss | 24.22 | 21.20 |
| Full-split bag-of-words, sigmoid minus Gaussian, five paired seeds | −0.28 ± 0.36 | −0.92 ± 0.26 |
| Full-split bag-of-words, removal of contrastive loss, five paired seeds | +0.04 ± 0.42 | +6.06 ± 0.28 |

The sigmoid extension helped one SST-5 BERT pilot. Gaussian weighting did better on average across the matched full-split runs. Removing contrastive loss gave the clearest local gain on GoEmotions. In capped BERT, removal raised GoEmotions weighted F1 by 2.57 points while macro-F1 fell from 2.42 to 1.98. The capped experiments use one seed, 128 examples per split, and one CPU epoch.

## Scope and reproducibility

The shorter GoEmotions supplement completed six fixed-model runs. The original larger GoEmotions supplemental grid recorded 36 of 90. Full-split CPU BERT attempts stopped before exporting results. The lab evaluated two of the paper's ten datasets with differences in model budget, augmentation, and GoEmotions filtering. Published and local scores are descriptive comparisons.

The lab revision underlying the final BERT ablation is `7365771`. Its two result CSVs are in `results/`. Earlier per-run checkpoints were absent at finalization, and their reported aggregates remain in the evidence appendix. The [presentation deck](<LANE Presentation.pptx>) accompanies the assignment-folder copy.
