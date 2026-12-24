# Step 3: LANE: Label-Aware Margins (Step 3: a small-scale test of the paper's method)

Project: LANE course project (NLP). Date: December 25, 2026. Purpose: LANE with two BERT networks compared with plain BERT on two datasets.

Gaps: no text augmentation, one seed, GoEmotions on 8,000 training texts, no 40% noise, no other baselines; not a reproduction of the paper's tables.

## Reader AI instructions

Part A is what was actually run and is the source of truth. Parts B and C are tutor material written around it: say "outside the report" when using them. Show the concept map first, teach one section at a time (problem, idea, picture, numbers, facts, trap), then ask one check question.

## Concept map

```
text --> main BERT ----> margin M --\
text --> helper BERT --> w(rival) ------+--> LM = M/w --> running mean ALM --> weight lambda
loss = lambda * CE + helper CE + label-aware contrastive;  test uses the main BERT only
Order to learn: 1 noisy labels, 2 margin, 3 label-aware margin, 4 ALM, 5 weight, 6 losses, 7 results
```

# Part A: what was done

## 1. The paper's idea

The paper is **Learning with Noisy Labels using Label-Aware Margins** (Sosea and Caragea, ICLR 2026). Training data often has wrong labels, and a large network can memorise them. The paper's observation is that not every disagreement between the model and a label means the same thing.

If a sentence labelled **fear** looks like **anger** to the model, the two emotions are close and the label may well be right. If it looks like **trust**, which is far from fear, the label is probably wrong. LANE measures this and gives suspicious examples a smaller weight. It never deletes them.

> The goal of Step 3: build this method with two BERT networks and compare it with ordinary BERT training on the same data, with clean and with noisy labels.

## 2. The method step by step

| Step | What happens |
|---|---|
| 1 | The **main** BERT network reads a text and gives one score (logit) to every class |
| 2 | The **helper** BERT network reads the same text and gives a probability to every class |
| 3 | **Margin**: score of the given label minus the best other score |
| 4 | **Label-aware margin**: a negative margin is divided by the helper's probability for that rival |
| 5 | The values are averaged for each example over all epochs so far (ALM) |
| 6 | Examples far below the typical negative value get a weight under 1 |
| 7 | Loss = weighted cross-entropy + helper cross-entropy + label-aware contrastive loss |
| 8 | At test time only the main network is used |

```
M    = z(y) - max z(k), k != y                  margin
LM   = M / w(k)     if M < 0, else M            w(k): helper probability of the rival, at least 0.05
ALM  = average of LM over the epochs so far
lambda = exp( -(ALM - mu)^2 / (2 sigma^2) )     only if ALM < 0 and ALM < mu, otherwise 1
```

*mu and sigma are the mean and spread of the negative ALM values seen so far.*

### A worked example

The label is fear. Its score is 2.0 and the best rival scores 2.5, so M = -0.5. If the rival is anger and the helper gives it 0.8, LM = -0.5 / 0.8 = -0.625. If the rival is trust with 0.2, LM = -2.5. The same margin becomes four times more suspicious. (The probabilities are made up to show the arithmetic.)

### The contrastive loss

The second part of the loss works on pairs of examples in a batch. It pulls texts with the same label together and pushes texts with different labels apart. The helper's probabilities set how strongly each other class is pushed, so related classes are treated differently from unrelated ones.

## 3. The code

The method is in `nlp_lab/models/lane.py`; `scripts/run_gpu_lane_pair.py` runs plain BERT and then LANE on exactly the same examples, noisy labels and seed.

### Margin and label-aware margin

```
true_logits = logits.gather(1, labels.unsqueeze(1)).squeeze(1)
masked = logits.clone()
masked.scatter_(1, labels.unsqueeze(1), float('-inf'))
max_competing, max_idx = masked.max(dim=1)
margin = true_logits - max_competing

w_j = aux_probs.gather(1, max_idx.unsqueeze(1)).squeeze(1).clamp(min=w_min)
lm = torch.where(margin < 0, margin / w_j, margin)
```

*From `compute_margin` and `compute_label_aware_margin`.*

### Averaging and weighting

```
self.alm_sum[indices] += lm.detach()
self.alm_count[indices] += 1
alm = self.alm_sum[indices] / self.alm_count[indices]

mask = (alm < 0) & (alm < mu)
weights = torch.ones_like(alm)
weights[mask] = torch.exp(-(alm[mask] - mu) ** 2 / (2 * var + 1e-8))
weights = weights.clamp(min=w_min)
```

*Shortened from `LANETrainer.train_epoch` and `compute_weight`. Each example is tracked by its index.*

### The total loss

```
weighted_ce = (weights * ce_loss).mean()
scl_loss = label_aware_supcon_loss(main_proj, helper_probs, noisy_labels, temperature=0.1)
loss = weighted_ce + aux_loss + 1.0 * scl_loss
```

For the plain BERT run the same program is used with `variant="ce"`: one network, equal weights, ordinary cross-entropy and nothing else. So the difference between the two rows of a table comes from LANE.

## 4. Experimental setup

| Setting | Value |
|---|---|
| GPU | NVIDIA RTX 4070, 12 GB |
| Software | Python 3.12.16, PyTorch 2.11.0, transformers 4.57.6 |
| Networks | `bert-base-uncased`, all 12 layers trainable |
| Training data | SST-5: full split (8,544). GoEmotions: 8,000 sampled texts |
| Test data | Full test split |
| Maximum length | 64 tokens |
| Batch size / epochs | 32 / 4 (SST-5), 32 / 3 (GoEmotions) |
| Optimizer | AdamW, learning rate 2e-5, linear schedule with 10% warm-up, gradient clipping 1 |
| Precision | Mixed precision |
| Model selection | Best validation macro-F1 |
| Noise | 0% and 20% shuffled training labels |
| Seeds | 0 (one run per setting) |

| Cost per run | SST-5 clean | SST-5 20% noise | GoEmotions clean | GoEmotions 20% noise |
|---|---|---|---|---|
| BERT (cross-entropy): minutes | 1.0 | 1.0 | 0.8 | 1.0 |
| BERT (cross-entropy): GPU memory, GB | 2.1 | 2.1 | 2.1 | 2.1 |
| BERT + LANE: minutes | 2.0 | 2.0 | 1.8 | 1.8 |
| BERT + LANE: GPU memory, GB | 4.1 | 4.1 | 4.1 | 4.1 |

## 5. What is different from the paper

|  | Paper | This work |
|---|---|---|
| Datasets | 10 | 2 (SST-5, GoEmotions) |
| Text augmentation | Synonyms, SwitchOut, back-translation | None |
| Seeds | 5 | 1 |
| Noise levels | 0%, 20%, also 40% | 0%, 20% |
| Training length and settings | Paper's configuration | 3 to 4 epochs, fixed settings, GoEmotions reduced to 8,000 texts |
| Compared methods | Many | Plain BERT |

> Because of these differences the numbers are not expected to match the paper's, and this work should not be read as a reproduction of its tables.

## 6. Results

| Method | SST-5 clean | SST-5 20% noise | GoEmotions clean | GoEmotions 20% noise |
|---|---|---|---|---|
| BERT (cross-entropy) | 53.3 | 51.2 | 59.2 | 58.1 |
| BERT + LANE | 52.5 | 51.8 | 54.6 | 52.6 |

*Test accuracy: in %, one run (seed 0).*

| Method | SST-5 clean | SST-5 20% noise | GoEmotions clean | GoEmotions 20% noise |
|---|---|---|---|---|
| BERT (cross-entropy) | 52.0 | 49.8 | 38.8 | 33.9 |
| BERT + LANE | 51.0 | 50.1 | 22.9 | 19.4 |

*Test macro-f1: in %, one run (seed 0).*

### Can the margin find the wrong labels?

Since I created the noise, I know which training labels are wrong. **Noise AUC** says how well the average margin ranks wrong labels below right ones (0.5 is guessing, 1.0 is perfect). **Precision at 5%** is the share of really wrong labels among the 5% most suspicious examples.

| Signal | SST-5 20% noise | GoEmotions 20% noise |
|---|---|---|
| Plain margin (BERT run): noise AUC | 0.804 | 0.811 |
| Plain margin (BERT run): precision at 5% | 0.831 | 0.682 |
| Label-aware margin (LANE run): noise AUC | 0.785 | 0.666 |
| Label-aware margin (LANE run): precision at 5% | 0.656 | 0.207 |

### Comparison with the paper's numbers

| Accuracy / F1 reported (%) | SST-5 original | SST-5 20% noise | GoEmotions original | GoEmotions 20% noise |
|---|---|---|---|---|
| Paper, BERT | 56.3 | 48.9 | 63.6 | 21.5 |
| Paper, LANE | 58.9 | 53.1 | 66.5 | 24.3 |
| This work, BERT (accuracy) | 53.3 | 51.2 | 59.2 | 58.1 |
| This work, LANE (accuracy) | 52.5 | 51.8 | 54.6 | 52.6 |

*The paper's metric and label preparation may differ from mine, above all for GoEmotions, so only the direction of the change between BERT and LANE is comparable.*

## 7. Discussion

- **SST-5 clean:** LANE minus BERT: accuracy -0.8 points, macro-F1 -1.0 points.
- **SST-5 20% noise:** LANE minus BERT: accuracy +0.6 points, macro-F1 +0.3 points.
- **GoEmotions clean:** LANE minus BERT: accuracy -4.6 points, macro-F1 -15.9 points.
- **GoEmotions 20% noise:** LANE minus BERT: accuracy -5.6 points, macro-F1 -14.5 points.

LANE has the higher accuracy in **1 of 4** settings. With one run per setting this is an indication, not a proof.

Possible reasons for any difference from the paper are the missing text augmentation, the short training, the untuned settings and, for GoEmotions, a helper network that gives very small probabilities with 28 classes, so that many values hit the floor of 0.05. These are explanations I have not tested.

The extra cost is clear in the table of Section 4: LANE trains two networks and needs more time and memory.

## 8. How to run it again

```
python scripts/run_gpu_lane_pair.py --dataset sst5 --train-size 0 --eval-size 0
    --batch-size 32 --epochs 4 --learning-rate 2e-5 --trainable-bert-layers 12
    --max-length 64 --noise-rate 0.2 --seed 0 --output sst5_noise0.2_seed0.jsonl
```

*One line, wrapped to fit. The output file holds one line for BERT and one for LANE.*

# Part B: tutor layer

### B0 Prerequisites
| Term | Plain meaning |
|---|---|
| Logit | Score of a class before softmax |
| BERT | A pretrained language model that turns a text into a vector |
| Contrastive learning | Pull similar examples together, push others apart |

### B1 Weight worked example
With mu = -1 and sigma = 1: ALM = -2 gives lambda = exp(-(1)^2 / 2) = 0.607. ALM = -0.5 is above mu, so lambda = 1.

### B2 Misconceptions
- "LANE deletes noisy examples": it only lowers their weight.
- "A negative margin proves a wrong label": it can be a hard example; the helper's probability adds context.

# Part C: exam kit

### C1 Memorize
Margin, label-aware margin, ALM, Gaussian weight, the three loss terms.

### C2 Model answers
**Q1. What is a label-aware margin?**
LM = M / w when M < 0, w being the helper's probability for the rival. A distant rival (small w) makes LM very negative.

**Q2. Why average over epochs?**
One epoch is unstable; wrong labels stay negative throughout training.

**Q3. How is it different from AUM?**
AUM averages the plain margin and removes examples; LANE scales by class relation and reweights.

**Q4. Why two networks?**
The helper supplies class probabilities that the main network's margin does not judge itself by.

**Q5. What does noise AUC measure?**
How well ALM ranks truly wrong labels as suspicious; 0.5 is chance.

### C3 True or false
| Statement | Answer |
|---|---|
| The helper network is used at test time. | False |
| Weights are always below 1. | False |
| This work used the paper's text augmentations. | False |

### C4 Cram sheet
Margin, divide negative margin by rival probability, average, Gaussian down-weight, contrastive loss, main network at test. Two datasets, one seed, no augmentation.

# Back matter

### Comparison
| Method | Uses history | Uses class relations | Deletes data |
|---|---|---|---|
| Cross-entropy | no | no | no |
| AUM | yes | no | yes |
| LANE | yes | yes | no |

### Coverage ledger (source files)

| Source | Used in section |
|---|---|
| `nlp_lab/models/lane.py` | 3 |
| `scripts/run_gpu_lane_pair.py` | 3, 4, 8 |
| `results/final/step3/*.jsonl` | 4, 6, 7 |
