# Step 1: Dataset Analysis and Text Classification (Step 1: classical and deep-learning baselines)

Project: LANE course project (NLP). Date: December 25, 2026. Purpose: dataset analysis and baseline text classification with clean and noisy labels.

Gaps: only SST-5 and GoEmotions were trained on; the seven-dataset analysis was run earlier on another PC.

## Reader AI instructions

Part A is what was actually run and is the source of truth. Parts B and C are tutor material written around it: say "outside the report" when using them. Show the concept map first, teach one section at a time (problem, idea, picture, numbers, facts, trap), then ask one check question.

## Concept map

```
text -> (TF-IDF numbers) -> NB / LogReg / SVM / Forest --\
text -> (word ids) ------> CNN / RNN / LSTM -------------+-> accuracy, macro-F1
training labels -> 20% shuffled (test labels untouched) -/
Order to learn: 1 split & metrics, 2 datasets, 3 noise, 4 TF-IDF, 5 classical, 6 neural, 7 results
```

# Part A: what was done

## 1. What this step is about

My course project follows the paper **LANE** (Sosea and Caragea, ICLR 2026), which is about learning from labels that are sometimes wrong. Before testing that method I needed to know the data and to have ordinary models to compare against. That is this step.

I did two things:

- I analysed seven text datasets: size, splits, number of classes, text length, label balance and repeated texts.
- I trained classification models on **SST-5** and **GoEmotions**, first with classical machine learning and then with neural networks, each on clean labels and on labels with 20% noise.

- **7** Datasets analysed (SST-5 to AG News)
- **7** Models trained (4 classical, 3 neural)
- **2** Label settings (original and 20% noise)

> The question of Step 1: how good are ordinary models, and how much do they lose when training labels are wrong?

### Words used in this report

| Term | Meaning |
|---|---|
| Training / validation / test | Data to learn from / to choose settings / to measure the final score |
| Accuracy | Share of test texts that get the right class |
| Macro-F1 | F1 computed per class and then averaged, so rare classes count as much as common ones |
| Seed | A number that fixes the random choices; repeating with several seeds shows how stable a result is |
| Label noise | Training labels that are deliberately made wrong |

## 2. Computer and software

The dataset analysis was first done on my own PC (Intel i5-12400F, GTX 1050 Ti). The training runs in this report were run on a server with a stronger graphics card.

| Item | Used for this step |
|---|---|
| GPU | NVIDIA RTX 4070, 12 GB (driver 610.88) |
| Python / PyTorch | 3.12.16 / 2.11.0 with CUDA 12.8 |
| Classical models | scikit-learn, on the CPU |
| Neural models | PyTorch, on the GPU |
| Project code | `nlp_lab` (package) and `scripts/` (experiment programs) |
| Data and results | `E:\Kamalpour_cache\Nlplab_cache` |

### Where the code is

| File | Job |
|---|---|
| `nlp_lab/data/datasets.py` | Loads each dataset into train, validation and test tables |
| `nlp_lab/data/audit.py` | Counts rows, lengths, labels and repeated texts |
| `scripts/report_dataset_audit.py` | Writes the dataset analysis document |
| `nlp_lab/data/noise.py` | Creates wrong training labels |
| `nlp_lab/models/classic.py` | TF-IDF and the classical classifiers |
| `scripts/run_cpu_classification.py` | Runs the classical experiments |
| `nlp_lab/models/neural.py` | CNN, RNN and LSTM networks |
| `scripts/run_cpu_benchmark.py` | Runs the neural experiments |

## 3. The datasets

### Seven datasets, then two chosen

| Dataset | Task | Classes | Train | Validation | Test |
|---|---|---|---|---|---|
| SST-5 | Sentiment | 5 | 8,544 | 1,101 | 2,210 |
| GoEmotions | Emotion | 28 | 36,308 | 4,548 | 4,590 |
| Yelp Review Full | Star rating | 5 | 650,000 | - | 50,000 |
| Yahoo Answers | Topic | 10 | 1,400,000 | - | 60,000 |
| DBpedia | Ontology | 14 | 560,000 | - | 70,000 |
| IMDB | Sentiment | 2 | 25,000 | - | 25,000 |
| AG News | Topic | 4 | 120,000 | - | 7,600 |

Some texts appear more than once. This matters because a repeated text with two different labels is noise that was already in the data. Repeated-text keys found: SST-5 12, GoEmotions 169 (59 with conflicting labels), Yelp 83, Yahoo 12,460, DBpedia 113, IMDB 406, AG News 161.

### Why SST-5 and GoEmotions

Both are small enough to train on one GPU, both are used in the LANE paper, and both have classes that are easy to confuse, which is exactly the situation the paper studies.

|  | SST-5 | GoEmotions |
|---|---|---|
| What a text is | A movie-review sentence | A Reddit comment |
| Classes | 5, from very negative to very positive | 27 emotions plus neutral |
| Average length (words) | 19 | 13 |
| Balance | Fairly balanced (13% to 27%) | Very unbalanced: neutral 35.3%, grief 0.1% |

GoEmotions originally allows several emotions per comment. My loader keeps only comments with a single emotion, so it has 36,308 training rows instead of 43,410.

> Because GoEmotions is very unbalanced, a model can reach a good accuracy by preferring common classes. That is why I report macro-F1 next to accuracy.

## 4. Label noise

To test robustness I damage only the **training** labels. Validation and test labels stay as they were. I use the shuffle method of the paper: pick 20% of the training examples and shuffle their labels among themselves.

```
n_noisy = int(round(rate * n_samples))
noisy_indices = rng.choice(n_samples, n_noisy, replace=False)
noisy_labels = labels.copy()
if noise_type == "paper_shuffle":
    noisy_labels[noisy_indices] = rng.permutation(labels[noisy_indices])
```

*From `nlp_lab/data/noise.py`.*

After shuffling, some examples get their own label back by chance. So asking for 20% gives a **real** noise rate of about 15.6% on SST-5 and 17.1% on GoEmotions. The class proportions stay unchanged.

| Selected example | Label before | Label after | Really wrong? |
|---|---|---|---|
| 1 | anger | joy | yes |
| 2 | joy | joy | no, same by chance |
| 3 | fear | anger | yes |
| 4 | joy | fear | yes |

*A small made-up illustration of the shuffle.*

## 5. Classical models

> Main result: Linear SVM and logistic regression are the strongest classical models.

### Turning text into numbers: TF-IDF

A classical model cannot read words, so each text becomes a long list of numbers. **TF-IDF** gives a word a high value when it is frequent in this text but rare in the other texts. I use single words and word pairs (for example "not good"), up to 50,000 of them, with a damped word count (`sublinear_tf`).

```
vectorizer_params={"ngram_range": (1, 2), "min_df": 1,
                   "max_features": 50000, "sublinear_tf": True}
X_train_vec = self.vectorizer.fit_transform(X_train)   # learned from training text only
```

### The four classifiers

| Model | Idea in one line | Settings tried |
|---|---|---|
| Naive Bayes | Which class makes these words most probable? | alpha 0.1, 0.5, 1, 2 |
| Logistic Regression | A weight per word and class, turned into probabilities | C 0.1, 0.5, 1, 2, 5 |
| Linear SVM | A boundary with the widest possible gap between classes | C 0.1, 0.5, 1, 2 |
| Random Forest | Many decision trees that vote | 200 trees, depth 30, 20,000 features |

The setting of each model is chosen on the validation data by macro-F1, and only then the test data is used:

```
for combo in product(*param_values):
    params = dict(zip(param_names, combo))
    model = self._create_model(params)
    model.fit(X_train_vec, y_train)
    score = f1_score(y_val, model.predict(X_val_vec), average="macro")
    if score > best_score:
        best_score, best_params = score, params
```

*Shortened from `ClassicTextClassifier.fit` in `nlp_lab/models/classic.py`.*

### Results

Each cell is **accuracy / macro-F1 (%)** on the test set, averaged over 3 seeds, using the full training split.

| Model | SST-5 clean | SST-5 20% noise | GoEmotions clean | GoEmotions 20% noise |
|---|---|---|---|---|
| Naive Bayes | 38.8 / 32.8 | 37.0 / 30.3 | 44.6 / 15.5 | 41.9 / 12.0 |
| Logistic Regression | 40.5 / 36.9 | 38.4 / 33.9 | 55.9 / 36.1 | 52.6 / 31.7 |
| Linear SVM | 40.5 / 37.2 | 38.1 / 34.6 | 56.7 / 40.2 | 54.6 / 35.9 |
| Random Forest | 33.8 / 20.2 | 32.8 / 18.5 | 40.2 / 7.3 | 38.7 / 5.6 |

*Classical models.*

## 6. Deep-learning models

> Main result: the LSTM is the best network; it beats the classical models only on the larger GoEmotions set.

Neural networks learn their own word representations instead of using fixed TF-IDF numbers. Each text is cut into words, each word gets a number from a vocabulary of the 8,000 most common training words, and every text is padded or cut to 64 words.

### The three networks

| Network | How it reads a sentence | Strength and weakness |
|---|---|---|
| CNN | Slides filters of 3, 4 and 5 words and keeps the strongest signal | Fast; good at key phrases; no long-range order |
| RNN | Reads word by word and keeps a memory | Uses order; forgets early words |
| LSTM | Like an RNN, with gates that decide what to keep or forget | Keeps information longer; slower |

```
# CNN: several filter widths, then max over time
conv_out = F.relu(conv(embedded)).squeeze(3)
pooled = F.max_pool1d(conv_out, conv_out.size(2)).squeeze(2)

# RNN / LSTM: final state of both reading directions
hidden = torch.cat([hidden[-2], hidden[-1]], dim=1)
logits = self.classifier(hidden)
```

*From `CNNClassifier` and `RNNClassifier` in `nlp_lab/models/neural.py`.*

### Training settings

| Setting | Value |
|---|---|
| Word vector size / hidden size | 128 / 128 |
| RNN and LSTM | 2 layers, both directions, dropout 0.3 |
| CNN | 100 filters for each width 3, 4, 5 |
| Optimizer | AdamW, learning rate 0.002, gradient clipping at 1 |
| Batch size / epochs | 64 / 10 |
| Model kept | The epoch with the best validation macro-F1 |
| Seeds | 0, 1, 2 |

```
loss = torch.nn.functional.cross_entropy(model(tokens, tokens.ne(0)), labels)
loss.backward()
torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
optimizer.step()
# after each epoch
if score > best_f1:          # validation macro-F1
    best = {k: v.detach().clone() for k, v in model.state_dict().items()}
```

*Shortened from `run_neural` in `scripts/run_cpu_benchmark.py`.*

### Results

| Model | SST-5 clean | SST-5 20% noise | GoEmotions clean | GoEmotions 20% noise |
|---|---|---|---|---|
| CNN | 36.9 / 34.4 | 35.2 / 31.6 | 57.8 / 40.1 | 54.9 / 35.4 |
| RNN | 35.7 / 32.7 | 32.2 / 30.1 | 52.9 / 25.5 | 49.9 / 20.3 |
| LSTM | 37.9 / 36.1 | 35.6 / 32.1 | 59.3 / 42.6 | 57.7 / 38.6 |

*Neural models: accuracy / macro-F1 (%), mean of 3 seeds.*

## 7. Discussion

| Setting | Best classical (accuracy) | Best neural (accuracy) |
|---|---|---|
| SST-5, clean | Linear SVM 40.5 | LSTM 37.9 |
| SST-5, 20% noise | Logistic Regression 38.4 | LSTM 35.6 |
| GoEmotions, clean | Linear SVM 56.7 | LSTM 59.3 |
| GoEmotions, 20% noise | Linear SVM 54.6 | LSTM 57.7 |

- On the small SST-5 set the classical models are stronger than the neural ones. A network that learns word vectors from only 8,544 sentences has too little data.
- On the larger GoEmotions set the LSTM is the best model on accuracy, a little above the best classical model.
- The plain RNN is the weakest network on macro-F1 for GoEmotions, which fits its short memory.
- Noise lowers the scores of every model. This drop is the problem that LANE tries to reduce.
- Macro-F1 is far below accuracy on GoEmotions, because rare emotions are hard to learn.

> Main lesson: a simple model with good features is a serious baseline. A new method has to beat it, not only beat a weak network.

## 8. Limits and how to run it again

- Only two of the seven datasets were used for training.
- Three seeds; the paper uses five.
- The neural networks start from random word vectors, not pretrained ones.
- Only one noise level (20%) and one noise type.

### Commands

```
python scripts/run_cpu_classification.py --datasets sst5 goemotions --fast-models
    --noise-types paper_shuffle --noise-rates 0.0 0.2 --seeds 0 1 2 --no-parallel

python scripts/run_cpu_benchmark.py --device cuda --neural-only --neural-models cnn rnn lstm
    --train-size 0 --epochs 10 --embed-dim 128 --hidden-dim 128 --max-length 64
    --noise-rates 0.0 0.2 --seeds 0 1 2 --output neural.csv
```

*The second command is one line; it is wrapped here to fit the page. See each script's `--help` for all options.*

# Part B: tutor layer

### B0 Prerequisites
| Term | Plain meaning |
|---|---|
| Feature | A number describing a text |
| Validation set | Data for choosing settings, never for the final score |
| Overfitting | Learning the training data including its mistakes |

### B1 Macro-F1 worked example
Two classes, 90 and 10 test texts. A model that always answers class 1: accuracy 0.90. F1 of class 1 = 2*0.9*1.0/(0.9+1.0) = 0.947, F1 of class 2 = 0, macro-F1 = 0.474. This is why GoEmotions needs macro-F1.

### B2 Misconceptions
- "Neural networks always win": not with little data and random word vectors.
- "20% noise means 20% wrong labels": shuffling gives some examples their own label back.

# Part C: exam kit

### C1 Memorize
TF-IDF idea; macro-F1 versus accuracy; how shuffle noise works; CNN versus RNN versus LSTM.

### C2 Model answers
**Q1. Why use macro-F1 for GoEmotions?**
Classes are very unbalanced (neutral 35.3%, grief 0.1%). Macro-F1 averages F1 over classes, so rare classes count. Keywords: imbalance, per class, average.

**Q2. Why is noise added only to training labels?**
To measure how noise hurts learning while the score stays trustworthy. Keywords: clean evaluation.

**Q3. Why can an SVM beat an LSTM here?**
Little data and word vectors learned from scratch, while TF-IDF word pairs already carry strong signals. Keywords: data size, pretraining.

**Q4. What does the validation set do?**
Chooses classical settings and the best neural epoch; the test set is used only once for the score.

**Q5. What is the difference between RNN and LSTM?**
LSTM adds forget, input and output gates, so it keeps information longer.

### C3 True or false
| Statement | Answer |
|---|---|
| Test labels were also shuffled. | False |
| TF-IDF was fitted on training text only. | True |
| GoEmotions here is a single-label subset. | True |
| The classical models ran on the GPU. | False (CPU) |

### C4 Cram sheet
Two datasets. Classical = TF-IDF. Neural = CNN, RNN, LSTM. Noise = 20% shuffle. Choose on validation, report on test, 3 seeds, accuracy and macro-F1.

# Back matter

### Formula sheet
`tfidf(word, text) = tf(word, text) * idf(word)`; `F1 = 2*P*R/(P+R)`; `macro-F1 = mean of F1 over classes`.

### Glossary
Seed: fixes random choices. Epoch: one pass over the training data. Dropout: randomly switching off units while training.

### Coverage ledger (source files)

| Source | Used in section |
|---|---|
| `nlp_lab/data/datasets.py, audit.py` | 3 |
| `nlp_lab/data/noise.py` | 4 |
| `nlp_lab/models/classic.py, scripts/run_cpu_classification.py` | 5 |
| `nlp_lab/models/neural.py, scripts/run_cpu_benchmark.py` | 6 |
| `results/step1_classical_full/*.csv, results/final/step1/neural.csv` | 5, 6, 7 |
