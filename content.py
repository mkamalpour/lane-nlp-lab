"""Assignment and paper explanations shown in the workspace."""
from core.paper import AUTHORS_CODE, PAPER_URL

GUIDE = f"""
### From the archive to your report

1. **Dataset** · Load the demo, SST-5, or GoEmotions. Keep the archives zipped.
2. **Training noise** · Preview paper-style shuffle or a targeted noise rule. Record both the selected percentage and the percentage whose labels changed.
3. **Classic baselines** · Run TF-IDF classifiers at 0%, 10%, 20%, and 40% with three seeds for the course exercise.
4. **LANE training** · Check a short run and inspect sample weights, the validation curve, and test confusions.
5. **Comparisons** · Match CE and LANE settings. Use shuffle at 0%, 20%, and 40% to line up with the published benchmark. Add one approved variation for your project.
6. **Export** · Download results, tables, figures, and split metadata. Explain gains, failures, and protocol differences in your report.

SST-5 uses **accuracy** and GoEmotions uses **weighted F1** for paper comparisons. Use **macro-F1** to discuss the classic exercise across classes. Both held-out splits retain their supplied labels.

[Published LANE paper]({PAPER_URL}) · [Authors' repository]({AUTHORS_CODE})
"""

CONCEPTS = """
### Explain the method in class

**Training-label noise.** A review or comment can be paired with an incorrect or ambiguous label. Watch how the model scores its assigned label during training.

**Margin.** Subtract the strongest competing logit from the assigned label's logit. If fear scores 1.2 and anger scores 1.8, the margin is −0.6.

**Label-aware margin.** The auxiliary network outputs one probability per class. For a negative margin, divide by the strongest competing class's probability. A probability of 0.8 gives −0.75, while 0.2 gives −3.0. A smaller probability makes the discrepancy count more.

**ALM and weighted cross-entropy.** Average each example's label-aware margins over training. LANE uses the mean of negative ALMs as a threshold and smoothly downweights the lower tail. Large negative values are signals for inspection.

**Label-aware supervised contrastive loss.** Same-label examples and augmented copies provide positives. Dissimilar-label examples appear in the denominator, with the auxiliary model's probabilities changing their influence.

**Ablations.** LANE-sim uses plain margins in the weighting step. LANE-alm sets all cross-entropy weights to one. Compare both with LANE and plain CE under matching settings.

### Prepare for questions

- Why do we select models using validation and report their final score on test?
- Why can shuffling 20% of training labels change fewer than 20%?
- How do the auxiliary network and sample weighting address ambiguity?
- Which design choices differ between your local run and the paper's setup?
- Where did your variation help, struggle, or have inconsistent results across seeds?
"""
