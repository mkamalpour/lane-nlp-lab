# LANE on SST-5 and GoEmotions

**NLP course · University of Mazandaran · Dr. Meisam Rostaei**

**December 4, 2026.** This report presents a bounded reproduction of LANE on SST-5 and GoEmotions, with full-split local neural experiments, capped BERT experiments, and a sigmoid-weighting extension.

## Timeline and completion

| # | Task | Outcome |
|---|---|---|
| 1 | Verify datasets and splits | Done for SST-5 and GoEmotions. |
| 2 | Map the paper to the lab code | Done. The method and experiment mapping are in §2. |
| 3 | Run the initial SST-5 BERT pilot | Done across 30 runs. |
| 4 | Evaluate classical classifiers | Done for the core grid on both datasets and the six-run GoEmotions supplement. The original, larger GoEmotions supplemental grid was curtailed after 36 of 90 runs. |
| 5 | Run full-split neural experiments | Done across 200 bag-of-words runs. |
| 6 | Evaluate ablations, label weights and semantic noise | Done. The report includes 15 wheel-noise runs and the paired ablation results. |
| 7 | Compare BERT methods on both datasets | Done across six capped comparison runs and two final contrastive ablations. |
| 8 | Evaluate the method at full dataset scale | Done with the bag-of-words encoder. Full-split BERT fine-tuning was started and stopped before result export because of CPU runtime. |
| 9 | Write the final discussion and prepare the presentation | Done. See §9 and the eight-slide [LANE presentation](<LANE Presentation.pptx>). |

## 1. Research question

Can a classifier learn effectively when some training labels are wrong? Sosea and Caragea’s LANE method uses the model’s training history and the labels it considers plausible to estimate how much each example should influence training. This project tests that idea on five-class sentiment classification (SST-5) and fine-grained emotion classification (GoEmotions). It also tests whether a different weighting curve can improve the existing LANE implementation under matched conditions. [ICLR 2026 paper](https://www.cs.uic.edu/~cornelia/papers/2026_LANE_ICLR.pdf)

The official course sheet asks for a full-paper presentation with explanations of specialized concepts, class algorithms evaluated on the paper’s data or a comparable derivation, and a project agreed with the instructor. Under Path 1, an improvement attempt can be evaluated through its implementation, analysis and lessons even when results fall short of the target. Reproducing every published benchmark is the wider research goal for this project. The supplied paper is item **3** in the course list. See `Assignment.pdf`, §§2–6, and `Papers/3- ICLR-2026.pdf` in the course folder.

## 2. What the paper did

### The method

1. **Compute a margin.** If the assigned label is y and the strongest alternative is j, the margin is the logit for y minus the logit for j. A negative margin indicates disagreement with the annotation. It can also occur on a difficult example with a valid label.
2. **Make the margin label-aware.** A second BERT encoder produces a softmax distribution over labels for each input. For a negative margin M, divide M by the auxiliary probability for j. Keep positive and zero margins as they are. For example, M = −0.6 gives −0.75 when that probability is 0.8 and −3.0 when it is 0.2. The auxiliary distribution depends on the input.
3. **Average over training.** Track each example’s label-aware margins and average them to obtain its ALM. Ordinary AUM instead averages unscaled margins. In LANE, the mean of the negative ALMs is the threshold. Only scores below that threshold receive a reduced cross-entropy weight. The Gaussian factor is exp(−(ALM − mean)² / (2 × variance)) when variance is expressed as a variance, and samples above the threshold receive weight 1. The variance notation around Eqs. 4–6 is ambiguous, so document the chosen convention when implementing.
4. **Train jointly.** The main classifier uses weighted cross-entropy and a label-aware supervised contrastive objective. The contrastive term compares same-label positives and different-label negatives using the auxiliary soft assignments. The auxiliary classifier also has its own cross-entropy term.

[Paper §3, Algorithm 1, Eqs. 1–9 and Appendix A](https://www.cs.uic.edu/~cornelia/papers/2026_LANE_ICLR.pdf#page=4)

### The experiments

The authors used ten datasets with their provided splits. The main LANE setup used two uncased BERT-base encoders. They report an original batch size of 32 and 256 total examples with augmentation, using synonym replacement, SwitchOut, and backtranslation. In the main noise setting they selected 20% of training examples and shuffled the selected labels. They also evaluated the original labels and a 40% noise condition. Original labels can contain annotation errors. Main benchmark tables report five-run means and standard deviations. [Paper §§4–5 and Appendix C](https://www.cs.uic.edu/~cornelia/papers/2026_LANE_ICLR.pdf#page=6)

| Study | What the paper compared | What to do with these two datasets |
|---|---|---|
| Tables 2, 3 and 7 | Original labels, 20% shuffle and 40% noise. Baselines include plain BERT, Data Cartography subsets (E2L, H2L, AMG), NSE, PLF, AUM, SCL, LCL, DISC, UNICON and HMW. | Start with BERT CE and LANE at all three rates. Expand to methods with published rows if targeting the full benchmark. Table 7 marks some runs, including plain BERT, as nonconvergent. |
| Table 4 | LANE, LANE−sim (ordinary margins for weighting), LANE−alm (unit CE weights), and vanilla AUM. | Transfer the same ablation to both datasets at 0% and 20%. The paper’s ablation table uses four other datasets. |
| Table 5 and Figure 1 | Co-teaching and DivideMix on four other datasets. Weight distributions for changed and unchanged labels on three other datasets. | Replicate the weight analysis locally using the synthetic corruption mask. Treat a two-network baseline comparison as an additional experiment. |
| Table 6 | Backbone comparison with BERT and RoBERTa, including these two datasets. | Repeat CE and LANE with RoBERTa on original labels for broader paper coverage. |
| Table 8 | Fixed versus dynamic ALM cutoffs on Yelp and Yahoo. | Extend to these datasets if studying cutoff sensitivity. |
| Table 9 | ChatGPT and Llama-2 13B few-shot inference with deliberately mislabeled demonstrations. | Use the table as literature context. A repeat with different models would be a new experiment. The GoEmotions header here says macro-F1, while the main comparison uses weighted F1. |
| Table 10 | Semantic corruption. SST-5 uses ordinal distance and GoEmotions uses primary-emotion roots on Plutchik’s wheel. | SST-5 uses ordinal mode at γ = 1. GoEmotions has both the centroid condition and a wheel condition. The local wheel mapping assigns each secondary emotion to a root and places neutral at distance 2 from all emotion classes. |
| Table 11 | Comparison with interpolation-based label correction, including SST-5 and GoEmotions. | Include the published comparison in the discussion and add a local implementation if pursuing the broader benchmark. |

[Paper §6, Appendices C–H and tables](https://www.cs.uic.edu/~cornelia/papers/2026_LANE_ICLR.pdf)

## 3. Local data and environment

The ZIPs in `lane_lab/data` match the assignment ZIPs byte-for-byte. The loader successfully read both files. Use the existing splits in every experiment.

| Dataset | Labels | Train | Validation | Test | Paper metric |
|---|---:|---:|---:|---:|---|
| SST-5 | 5 ordered sentiment classes | 8,544 | 1,101 | 2,210 | Accuracy |
| GoEmotions | 27 emotions plus neutral | 36,308 | 4,548 | 4,590 | Weighted F1 |

GoEmotions counts are after keeping only exactly-one-label examples from the supplied simplified splits. The paper describes the broader collection, so equivalence to the authors’ evaluated subset is unverified. Report the local filter and denominators alongside any published-score comparison.

- **Dataset archives:** `G:\arshad\NLP\Assignment\SST-5.zip` and `G:\arshad\NLP\Assignment\go_emotions.zip`. Use the verified copies in `data/`.
- **Archive SHA-256:** SST-5 `4379c6b556745bbff83f858e425e9e51b4c4d0dee8b06d9ad0556d74e02804ef`. GoEmotions `525753ec1393ed7d55fdb385d5517f097ef80b8bdbd45765d89983b3fbe24822`.
- **Environment:** `H:\Lane_cache\env\python.exe`. The current PyTorch is `2.15.0+cpu` and reported CUDA unavailable. The machine has a GTX 1050 Ti with 4 GB of VRAM. A CUDA-capable environment and successful two-encoder memory test are needed for GPU training on this PC. A larger GPU is the practical route if the target batch cannot fit.
- **Model cache:** `H:\Lane_cache\huggingface` already contains BERT-base uncased. `run_lane.ps1` configures the cache and temporary paths. Keep datasets separate from model caches and save result CSVs under the project’s ignored `results/` directory.
- **Code provenance:** Lab commit `1f9d105` at inspection. The [authors’ linked GitHub repository](https://github.com/tsosea2/Label-Aware-Noise-Elimination) was empty when checked. Use the paper as the specification for an independent reproduction.

## 4. What the lab currently covers

| Component | Available in the lab | Work for closer paper reproduction |
|---|---|---|
| Datasets and corruption | Supplied splits, seeded shuffle, symmetric and asymmetric flips, ordinal and centroid-based semantic noise | Verify GoEmotions filtering and document the Plutchik mapping for the semantic appendix. |
| Classic models | TF-IDF with Naive Bayes, logistic regression, linear SVM, kNN, decision tree and random forest | Run the course matrix and export confusion counts and figures. |
| Neural methods | BERT CE, local LANE, LANE−sim, LANE−alm and simplified AUM-drop | Match the published AUM baseline. Add other comparator methods for full benchmark coverage. |
| Training | Two encoders for LANE, running per-example ALM, Gaussian weighting and label-aware contrastive loss. An optional historical ALM mode tracks moments across previously visited examples. | Review ALM statistic scope and update timing, similarity floor, loss reductions, normalized projection, temperature, and checkpoint selection. The completed assignment suites use the existing current-batch default. |
| Augmentation | Random deletion and swapping | Implement or recover the paper’s three augmentation methods and document the view mix. Smaller batches also change which examples appear together in the contrastive objective. |
| Outputs | UI report/export and CLI metrics and paper-comparison CSVs | Save per-seed run artifacts and confusion matrices. The current CLI writes its CSV at the end of the sweep. Use smaller jobs or incremental persistence before long runs. |

Treat scores from the current configuration as results for **local LANE**. Record any recovered paper settings and document assumptions about optimizer, training length, seed IDs, tokenizer limits and augmentation details before calling a run paper-aligned.

## 5. Existing results

The saved SST-5 pilot used uncased BERT-base on CPU, 100 training examples, 100 validation examples, 100 test examples, one epoch, batch size 8, and five seeds. The 30 runs are two methods × three noise settings × five seeds. Accuracy is shown as mean ± sample standard deviation in percentage points.

| Requested shuffle | Local SST-5 CE | Local SST-5 LANE | Paper SST-5 CE | Paper SST-5 LANE | Paper GoEmotions CE (weighted F1) | Paper GoEmotions LANE (weighted F1) |
|---:|---:|---:|---:|---:|---:|---:|
| 0% | 27.4 ± 2.61 | 23.6 ± 4.67 | 56.3 ± 0.6 | 58.9 ± 0.4 | 63.6 ± 1.2 | 66.5 ± 0.5 |
| 20% | 26.0 ± 0.71 | 21.8 ± 3.42 | 48.9 ± 3.7 | 53.1 ± 1.6 | 21.5 ± 2.8 | 24.3 ± 1.2 |
| 40% | 24.8 ± 1.64 | 22.4 ± 5.13 | Nonconvergent | 45.7 ± 1.3 | Nonconvergent | 20.5 ± 0.9 |

CE led local LANE at all three settings in this historical pilot. The small test split, single epoch, small training sample and implementation differences limit interpretation of both the local difference and the gap to the paper. Results from the new comparison are presented below.

Earlier one-epoch smoke checks exercised CE and local LANE at 20% requested noise with both the bag-of-words and BERT backbones. Those checks established that training could start and produce metrics. The experiment tables use the documented pilot and assignment runs.

The table below preserves the historical pilot results by seed. Each method cell gives accuracy, macro-F1 and weighted F1, in that order. Published values come from [Tables 2, 3 and 7](https://www.cs.uic.edu/~cornelia/papers/2026_LANE_ICLR.pdf).

| Target shuffle | Seed | Changed labels | CE | Local LANE |
|---|---:|---:|---:|---:|
| 0% | 0 | 0% | 26.00 / 8.25 / 10.73 | 22.00 / 9.13 / 12.08 |
| 0% | 1 | 0% | 32.00 / 16.87 / 22.90 | 29.00 / 14.39 / 19.31 |
| 0% | 2 | 0% | 26.00 / 8.25 / 10.73 | 17.00 / 12.71 / 11.83 |
| 0% | 3 | 0% | 27.00 / 13.55 / 18.40 | 27.00 / 12.47 / 15.80 |
| 0% | 4 | 0% | 26.00 / 8.25 / 10.73 | 23.00 / 8.51 / 11.18 |
| 20% | 0 | 16% | 26.00 / 8.25 / 10.73 | 22.00 / 8.32 / 10.93 |
| 20% | 1 | 17% | 25.00 / 8.06 / 10.48 | 25.00 / 8.00 / 10.40 |
| 20% | 2 | 13% | 27.00 / 9.70 / 12.75 | 17.00 / 12.04 / 11.79 |
| 20% | 3 | 14% | 26.00 / 13.61 / 18.35 | 25.00 / 8.13 / 10.57 |
| 20% | 4 | 17% | 26.00 / 8.25 / 10.73 | 20.00 / 8.45 / 11.18 |
| 40% | 0 | 32% | 26.00 / 8.25 / 10.73 | 25.00 / 12.56 / 16.85 |
| 40% | 1 | 30% | 25.00 / 11.26 / 14.98 | 25.00 / 8.06 / 10.48 |
| 40% | 2 | 33% | 25.00 / 8.00 / 10.40 | 16.00 / 11.77 / 11.53 |
| 40% | 3 | 26% | 22.00 / 10.88 / 14.55 | 28.00 / 12.01 / 15.99 |
| 40% | 4 | 31% | 26.00 / 8.25 / 10.73 | 18.00 / 10.96 / 13.76 |

The original pilot export used 1.5 as the SST-5 BERT baseline SD at 20% noise. The current lab and report use 3.7 from the conference PDF’s Table 3.

## 6. Experiment protocol

### Course classification exercise

Launch the lab from PowerShell and open the local address it prints.

```powershell
Set-Location 'G:\DataAnalyst\saved\vscode\lane_lab'
powershell -NoProfile -ExecutionPolicy Bypass -File .\run_lane.ps1
```

The course matrix uses seeds 0, 1, 2 and target rates 0%, 10%, 20%, and 40%. It covers symmetric, asymmetric and semantic noise (ordinal for SST-5 and centroid-based for GoEmotions). The 0% results are shared across noise types. TF-IDF fits on training text, hyperparameters are chosen with validation macro-F1, and test evaluation uses the supplied labels. The logistic optimizer is L-BFGS for SST-5 and seeded SAGA for the larger sparse GoEmotions problem. A separate paper-style shuffle grid compares Naive Bayes, logistic regression and linear SVM at 20% and 40%. Confusion counts remain in the project checkpoints so the Markdown report stays readable.

The vectorizer uses word unigrams and bigrams, sublinear term frequency and a 50,000-feature cap. The grids include Naive Bayes smoothing in {0.1, 0.5, 1}, logistic C in {0.5, 1, 5}, SVM C in {0.1, 0.5, 1}, cosine kNN with k in {1, 5, 15, 31}, decision tree depth in {10, 30, unlimited}, and a 100-tree random forest. The neighbor search depends on text features and can be reused across corruption seeds. Votes still use that run’s training labels.

### Main reproduction and analysis

1. **Profile both datasets.** Run CE and local LANE with a short subset on each. Check elapsed time, memory, full split loading, model initialization and saved outputs. Leave the existing CPU environment available if creating a separate GPU environment.
2. **Run full-split CE and LANE.** Use paired seeds 0–4 at 0%, 20% and 40% shuffle. Hold the split, backbone and corruption mask constant between methods. Only train labels are corrupted. Shuffle preserves overall training label counts and can leave selected examples unchanged. Save both requested and realized noise.
3. **Run the ablation and weight diagnostics.** Compare full LANE, LANE−sim, LANE−alm and AUM at 0% and 20%. Plot weight distributions for changed versus unchanged labels and compute noise-detection ROC-AUC and precision among the lowest-ALM examples on synthetic-noise runs. An unchanged example may still contain original annotation noise.
4. **Run semantic noise and broader paper checks.** Prioritize Table 10 on both datasets and the RoBERTa comparison for closer coverage, then use the study matrix in §2 to track which original baselines or analyses are still pending. Record differences as experimental choices.

The full-split local neural comparison uses learned bag-of-words embeddings, four epochs, batch size 128, seeds 0–4 and one augmented view per example. The selected checkpoint maximizes validation macro-F1. The matched methods at 0%, 20% and 40% requested shuffle are CE, Gaussian LANE and sigmoid LANE. The semantic tests use 20% requested corruption. The ablation adds ordinary-margin weighting, unit CE weights, simplified hard-drop AUM and the removal of the contrastive term at 0% and 20%. Full metrics, confusion counts, weight-bin counts and configurations are stored in the resumable checkpoints.

The assignment runner profiles **BERT CE, Gaussian LANE and sigmoid LANE** at 20% requested shuffle on both datasets on CPU. It uses 128 examples per split, one epoch, batch size 8 and seed 0. To resume these profiles or regenerate the results section, run the assignment commands:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\run_lane.ps1 assignment bert
powershell -NoProfile -ExecutionPolicy Bypass -File .\run_lane.ps1 assignment report
```

For a full local-BERT matrix, use the lab's `cli` command with `--backbone bert-base-uncased --rates 0 0.2 0.4 --seeds 0 1 2 3 4` without dataset caps. Set the profiled training and device configuration explicitly. Use new output paths for full experiments. In the paper-aligned implementation, record the effective contrastive batch and augmentation mix separately from the original batch size.

The six capped BERT fits finished in approximately 41–125 seconds each. Training set sizes in the two full datasets are about 67 and 284 times the cap. The timings are only a rough indication of the cost of a full epoch, since validation, tokenizer overhead and startup scale differently. Full BERT training, the paper’s remaining baselines, and its RoBERTa, few-shot LLM, and interpolation comparisons are outside the completed local measurements.

## 7. Extension proposal and comparison

**Question.** Does a sigmoid weight function improve LANE’s robustness compared with the Gaussian function under identical conditions? This is a focused first extension because the lab already exposes `LANE + sigmoid weights [idea]` and it changes one part of the objective. The sigmoid uses a standardized ALM and gives an exponentially decaying tail, whereas Gaussian reweighting decays with squared distance. It can therefore retain more influence for extremely low-margin examples, while it may also retain more wrong-label signal.

**Design.** Compare CE, local LANE Gaussian, and local LANE sigmoid on both datasets with five matched seeds. Use 20% shuffle and 20% semantic corruption as the main settings. Include 0% and 40% shuffle to check performance across noise levels. Keep the backbone, ALM statistics, augmentation, optimizer, epoch budget and checkpoint policy fixed. Use the existing preset through the comparison UI or include it with `--configs` in the CLI. Keep corruption identities for evaluation only.

**Decision rule.** Report paired per-seed deltas in SST-5 accuracy and GoEmotions weighted F1, with macro-F1 and per-class F1 as secondary outcomes. Give the direction and spread of the deltas by condition. Check whether a gain is consistent across seeds and whether rare GoEmotions labels lose recall. If gains are mixed or absent, inspect which examples received increased weight using the changed/unchanged plots and confusion matrices. The Guide’s Path 1 requires project agreement from the instructor.

**BERT pilot outcome.** At 20% requested shuffle, sigmoid increased SST-5 accuracy from 22.66% to 25.00% (+2.34 percentage points). It reduced GoEmotions weighted F1 from 18.62% to 15.26% (−3.36 points). Neither score exceeded the corresponding published LANE value. These tests use one seed and capped splits, so interpret both deltas as observations from the pilot.

**Full-split weighting result.** With the bag-of-words encoder and five paired seeds at 20% requested shuffle, sigmoid reduced SST-5 accuracy by 0.28 percentage points on average and GoEmotions weighted F1 by 0.92 points. It won one of five SST-5 pairs and zero of five GoEmotions pairs. The shared drop across both datasets supports keeping Gaussian weighting as the default in this implementation.

**Contrastive ablation.** Removing the contrastive term improved GoEmotions weighted F1 by 6.04 points with original labels and 6.06 points at 20% requested shuffle. It improved all five paired seeds in each setting. At 20% shuffle it scored 39.09, close to the plain cross-entropy result of 39.21. On SST-5 the mean improvement was 0.24 points with original labels and 0.04 points at 20% shuffle. This suggests that the contrastive term was the larger source of degradation in the local GoEmotions bag-of-words configuration. The paper's pretrained BERT representation and augmentation schedule need a separate matched ablation.

**GoEmotions linear baseline.** The validation-selected TF-IDF linear SVM achieved 50.48 ± 0.46 weighted F1 at 20% requested shuffle and 44.85 ± 0.53 at 40% over three seeds. Those scores exceed the corresponding numbers reported for LANE in Tables 3 and 7. The local GoEmotions subset and the authors’ precise data and training protocol cannot be verified as equivalent. The result establishes a strong baseline for the supplied archive. Testing the source of the score gap would require matching the authors’ data and protocol.

## 8. Presentation notes

The eight-slide [LANE presentation](<LANE Presentation.pptx>) accompanies the copy of this report in the course assignment folder.

1. Start with an ambiguous annotation and a clearly incorrect one. Explain how each can yield a negative margin.
2. Walk through the example in §2 and distinguish the logit margin, the auxiliary probability, the running ALM and the weight applied to cross-entropy.
3. Explain supervised contrastive learning by showing one input, a same-label positive, and a different-label negative. LANE uses both networks during training and the main classifier for prediction.
4. Describe the original, shuffled and semantic conditions, the ten-dataset benchmark, and the supplemental studies in the paper. Show why requested shuffle and actual changed-label rates differ.
5. Present the course classifier curves, the local ablation, the six BERT pilot runs, and the paired extension result. Distinguish original-annotation errors from the synthetic changed-label mask.
6. End with the concrete limits of the paper comparison, including the GoEmotions filtering, capped BERT compute and augmentation differences.

**Discussion question.** Why can a run configured for 20% shuffle change fewer than 20% of labels? Some shuffled labels land on examples that already have that class. Report both the requested fraction and the measured change rate.

**Discussion question.** What did the extension improve? The sigmoid curve helped in the SST-5 BERT pilot, but the paired full-split bag-of-words runs favored Gaussian weighting on average. The contrastive ablation produced the clearest local gain on GoEmotions.

## 9. Conclusion and scope

- [x] Both supplied archives match the project copies and load using their supplied splits.
- [x] Paper method, benchmarks and supplemental studies mapped to the lab.
- [x] Existing SST-5 pilot results recorded.
- [x] Complete the core classical experiment on both datasets and preserve its metrics, curves and confusion counts.
- The original three-seed grid for the supplemental GoEmotions classifiers was shortened to one seed at 20% corruption with fixed hyperparameters. Its results are reported separately.
- [x] Run matched BERT subset pilots on both datasets and document fidelity differences, seeds, resources and preprocessing.
- [x] Complete the local full-split ablations, weight analysis, semantic-noise experiments and extension comparisons. Record remaining published comparisons in §2.

The full-split experiments support retaining Gaussian weighting over the tested sigmoid alternative. The strongest observed LANE component effect was on GoEmotions, where disabling the contrastive term improved the bag-of-words model at both reported shuffle levels. The result motivates the matched BERT ablation recorded below.

The completed BERT evidence covers capped, one-epoch experiments on the supplied data. The full-split CPU BERT attempts were stopped before result export. The 200 bag-of-words runs provide the full-split neural comparison for this report. Further published baselines are outside the reported scope.

The measured-results tables preserve the previous experiments. Their original per-run checkpoint files were absent when this report was finalized.

## 10. Final BERT contrastive ablation

The final script completed one additional run per dataset using the existing uncased BERT-base snapshot, seed 0, 128 examples per split, one CPU epoch, batch size 8, and a learning rate of 3 × 10⁻⁵. Both runs requested 20% training-label shuffle. Gaussian LANE retained its auxiliary classifier and sample weighting while its contrastive coefficient was set to zero.

| Dataset | Labels changed | Accuracy | Macro-F1 | Weighted F1 | Primary metric change versus local Gaussian LANE |
|---|---:|---:|---:|---:|---:|
| SST-5 | 13.28% | 24.22 | 7.80 | 9.75 | +1.56 points accuracy |
| GoEmotions | 14.06% | 38.28 | 1.98 | 21.20 | +2.57 points weighted F1 |

Both ablation runs matched the plain BERT cross-entropy baseline on the reported metrics. The small test sets and single seed limit the conclusion to these pilots. On GoEmotions, weighted F1 rose while macro-F1 fell from 2.42 to 1.98, so the improvement did not extend across classes. The underlying lab revision is `7365771`. The two raw result CSVs are in the project's `results/` directory.

## References and local materials

- [Sosea and Caragea, *LANE: Learning with Noisy Labels Using Label-Aware Margins*, ICLR 2026, conference PDF](https://www.cs.uic.edu/~cornelia/papers/2026_LANE_ICLR.pdf)
- [Official proceedings listing under the alternate title](https://proceedings.iclr.cc/paper_files/paper/2026/hash/36bdca5db80dc82641cfa490d50529ab-Abstract-Conference.html)
- [GoEmotions dataset paper](https://aclanthology.org/2020.acl-main.372/)
- [LANE Lab README](README.md) and [experiment presets](core/experiments.py), relative to the project copy of this report.
- Local course guide `G:\arshad\NLP\Assignment\LANE_Assignment_Guide_Complete.md`

<!-- assignment-results-start -->

## Measured assignment results

Scores are percentages. Cells show mean ± sample SD when multiple seeds completed.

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

342 completed fits after hyperparameter selection.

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

**GoEmotions symmetric-noise curves.** Lines are in this order: Decision Tree, Linear SVM, Logistic Regression, Naive Bayes, Random Forest, kNN.

```mermaid
xychart-beta
    x-axis ["0%", "10%", "20%", "40%"]
    y-axis "Macro-F1 (%)" 0 --> 100
    line [29.39, 27.70, 24.77, 22.13]
    line [41.00, 39.76, 38.55, 34.78]
    line [37.13, 36.81, 35.94, 33.34]
    line [17.82, 17.97, 17.90, 17.69]
    line [30.79, 30.80, 30.08, 29.11]
    line [26.80, 26.89, 26.30, 25.28]
```

**SST-5 symmetric-noise curves.** Lines are in this order: Decision Tree, Linear SVM, Logistic Regression, Naive Bayes, Random Forest, kNN.

```mermaid
xychart-beta
    x-axis ["0%", "10%", "20%", "40%"]
    y-axis "Macro-F1 (%)" 0 --> 100
    line [27.30, 25.51, 24.51, 22.65]
    line [37.76, 36.12, 34.97, 31.21]
    line [38.88, 34.89, 35.18, 31.49]
    line [33.71, 33.27, 32.64, 30.12]
    line [28.76, 29.59, 29.21, 27.91]
    line [33.44, 31.98, 31.45, 29.00]
```

**TF-IDF comparison with published BERT LANE scores.** One local classifier is selected per dataset and condition by average validation macro-F1. Gaps summarize the reported scores under the respective setups.

| Dataset | Shuffle target | Validation-selected classifier | Metric | Local | Paper LANE | Gap (pp) |
| --- | --- | --- | --- | --- | --- | --- |
| GoEmotions | 20% | Linear SVM | Weighted F1 | 50.48 ± 0.46 | 24.3 ± 1.2 | +26.18 |
| GoEmotions | 40% | Linear SVM | Weighted F1 | 44.85 ± 0.53 | 20.5 ± 0.9 | +24.35 |
| SST-5 | 20% | Linear SVM | Accuracy | 37.57 ± 1.12 | 53.1 ± 1.6 | -15.53 |
| SST-5 | 40% | Linear SVM | Accuracy | 35.81 ± 0.67 | 45.7 ± 1.3 | -9.89 |

### Fast TF-IDF supplement

Full GoEmotions splits, 20% corruption, one seed and fixed settings. The classifier settings are 15 neighbors, depth 10 and 12 trees, respectively.

| Dataset | Noise | Target | Realized | Classifier | Seeds | Accuracy | Macro-F1 | Weighted F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GoEmotions | asymmetric | 20% | 20.0% | Decision Tree | 1 | 46.23 | 17.06 | 34.53 |
| GoEmotions | asymmetric | 20% | 20.0% | Random Forest | 1 | 49.93 | 27.23 | 43.91 |
| GoEmotions | asymmetric | 20% | 20.0% | kNN | 1 | 45.95 | 23.89 | 39.37 |
| GoEmotions | centroid | 20% | 20.0% | Decision Tree | 1 | 46.56 | 16.77 | 35.43 |
| GoEmotions | centroid | 20% | 20.0% | Random Forest | 1 | 49.76 | 28.42 | 44.63 |
| GoEmotions | centroid | 20% | 20.0% | kNN | 1 | 46.67 | 25.92 | 41.34 |

### Full-split bag-of-words neural experiments

200 complete runs.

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

**Sigmoid minus Gaussian on matching seeds.** Positive values favor sigmoid.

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

**Contrastive ablation minus Gaussian LANE on matching seeds.** Positive values favor using the auxiliary classifier and weighting without the contrastive term.

| Dataset | Noise | Target | Metric | Pairs | Difference (pp) | Wins |
| --- | --- | --- | --- | --- | --- | --- |
| GoEmotions | paper_shuffle | 0% | weighted_f1 | 5 | 6.04 ± 0.52 | 5/5 |
| GoEmotions | paper_shuffle | 20% | weighted_f1 | 5 | 6.06 ± 0.28 | 5/5 |
| SST-5 | paper_shuffle | 0% | acc | 5 | 0.24 ± 0.43 | 2/5 |
| SST-5 | paper_shuffle | 20% | acc | 5 | 0.04 ± 0.42 | 2/5 |

**Context against published BERT LANE scores.** These gaps are descriptive. The local split, training budget, backbone or augmentation may differ.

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

**LANE diagnostics at 20% requested shuffle.** The confusion counts pool the best-validation checkpoints. Weight summaries use the final training epoch.

| Dataset | Seeds | ALM ROC-AUC (%) | Precision at lowest 5% (%) | Changed weight <0.1 | Unchanged weight <0.1 | Largest test confusions |
| --- | --- | --- | --- | --- | --- | --- |
| GoEmotions | 5 | 61.55 ± 0.35 | 23.86 ± 1.17 | 4.1% | 2.6% | admiration → neutral (1165), approval → neutral (1125), annoyance → neutral (950) |
| SST-5 | 5 | 57.57 ± 1.06 | 19.30 ± 3.29 | 3.8% | 3.1% | very positive → positive (1186), neutral → negative (917), negative → positive (906) |

**Eight least frequent GoEmotions test labels.** Counts pool paired seed predictions at 20% requested shuffle.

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

15 complete runs.

| Dataset | Noise | Target | Realized | Method | Seeds | Accuracy | Macro-F1 | Weighted F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GoEmotions | emotion_wheel | 20% | 20.0% | CE baseline | 5 | 49.83 ± 0.12 | 22.79 ± 0.38 | 41.08 ± 0.27 |
| GoEmotions | emotion_wheel | 20% | 20.0% | LANE (local adaptation) | 5 | 45.83 ± 0.47 | 13.68 ± 1.06 | 34.42 ± 0.72 |
| GoEmotions | emotion_wheel | 20% | 20.0% | LANE + sigmoid weights [idea] | 5 | 45.23 ± 0.35 | 12.15 ± 0.67 | 33.34 ± 0.54 |

**Sigmoid minus Gaussian on matching seeds.** Positive values favor sigmoid.

| Dataset | Noise | Target | Metric | Pairs | Difference (pp) | Wins |
| --- | --- | --- | --- | --- | --- | --- |
| GoEmotions | emotion_wheel | 20% | weighted_f1 | 5 | -1.07 ± 0.32 | 0/5 |

### BERT subset comparison

6 complete runs.

| Dataset | Noise | Target | Realized | Method | Seeds | Accuracy | Macro-F1 | Weighted F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GoEmotions | paper_shuffle | 20% | 14.1% | CE baseline | 1 | 38.28 | 1.98 | 21.20 |
| GoEmotions | paper_shuffle | 20% | 14.1% | LANE (local adaptation) | 1 | 26.56 | 2.42 | 18.62 |
| GoEmotions | paper_shuffle | 20% | 14.1% | LANE + sigmoid weights [idea] | 1 | 18.75 | 1.88 | 15.26 |
| SST-5 | paper_shuffle | 20% | 13.3% | CE baseline | 1 | 24.22 | 7.80 | 9.75 |
| SST-5 | paper_shuffle | 20% | 13.3% | LANE (local adaptation) | 1 | 22.66 | 8.32 | 10.63 |
| SST-5 | paper_shuffle | 20% | 13.3% | LANE + sigmoid weights [idea] | 1 | 25.00 | 12.65 | 16.23 |

**Sigmoid minus Gaussian on matching seeds.** Positive values favor sigmoid.

| Dataset | Noise | Target | Metric | Pairs | Difference (pp) | Wins |
| --- | --- | --- | --- | --- | --- | --- |
| GoEmotions | paper_shuffle | 20% | weighted_f1 | 1 | -3.36 | 0/1 |
| SST-5 | paper_shuffle | 20% | acc | 1 | 2.34 | 1/1 |

**Context against published BERT LANE scores.** These gaps are descriptive. The local split, training budget, backbone or augmentation may differ.

| Dataset | Shuffle target | Local method | Metric | Local | Paper LANE | Gap (pp) |
| --- | --- | --- | --- | --- | --- | --- |
| GoEmotions | 20% | LANE (local adaptation) | Weighted F1 | 18.62 | 24.3 ± 1.2 | -5.68 |
| GoEmotions | 20% | LANE + sigmoid weights [idea] | Weighted F1 | 15.26 | 24.3 ± 1.2 | -9.04 |
| SST-5 | 20% | LANE (local adaptation) | Accuracy | 22.66 | 53.1 ± 1.6 | -30.44 |
| SST-5 | 20% | LANE + sigmoid weights [idea] | Accuracy | 25.00 | 53.1 ± 1.6 | -28.10 |

**LANE diagnostics at 20% requested shuffle.** The confusion counts pool the best-validation checkpoints. Weight summaries use the final training epoch.

| Dataset | Seeds | ALM ROC-AUC (%) | Precision at lowest 5% (%) | Changed weight <0.1 | Unchanged weight <0.1 | Largest test confusions |
| --- | --- | --- | --- | --- | --- | --- |
| GoEmotions | 1 | 62.07 | 33.33 | 5.6% | 0.0% | admiration → neutral (7), neutral → disappointment (5), disapproval → neutral (4) |
| SST-5 | 1 | 54.21 | 0.00 | 0.0% | 1.8% | positive → negative (36), neutral → negative (23), very positive → negative (22) |

<!-- assignment-results-end -->
