# Step 2: LSTM with Attention (Step 2: does attention help when labels are noisy?)

Project: LANE course project (NLP). Date: December 25, 2026. Purpose: does attention help an LSTM classify text when training labels are noisy?

Gaps: no pretrained word vectors, no settings search, attention weights not inspected.

## Reader AI instructions

Part A is what was actually run and is the source of truth. Parts B and C are tutor material written around it: say "outside the report" when using them. Show the concept map first, teach one section at a time (problem, idea, picture, numbers, facts, trap), then ask one check question.

## Concept map

```
words -> vectors -> BiLSTM states h_t -> attention weights alpha_t -> weighted sum -> class
                                   \-> (plain LSTM: final state only) -------------> class
Order to learn: 1 RNN, 2 LSTM gates, 3 attention, 4 masking, 5 experiment, 6 results
```

# Part A: what was done

## 1. The task

The second step of the assignment was to build an **LSTM with attention** and run it on the same two datasets as Step 1, **SST-5** (sentiment, 5 classes) and **GoEmotions** (emotion, 28 classes), with clean training labels and with 20% label noise. To see what attention really adds, I trained the same LSTM **without** attention in exactly the same way.

- **2** Models (LSTM, LSTM + attention)
- **8** Training runs (2 datasets, 2 noise settings)
- **1** Difference (only the attention layer)

> Question of Step 2: does letting the network choose which words matter give better results?

|  | SST-5 | GoEmotions |
|---|---|---|
| Train / validation / test | 8,544 / 1,101 / 2,210 | 36,308 / 4,548 / 4,590 |
| Text | Movie-review sentence | Reddit comment |
| Classes | 5 | 28 |

The noise is the same as in Step 1: 20% of the training examples have their labels shuffled among themselves. Because some get their own label back, the real share of wrong labels is about 15.6% on SST-5 and 17.1% on GoEmotions. Validation and test labels are never changed.

## 2. From LSTM to attention

### The LSTM

A **recurrent network** reads a sentence one word at a time and keeps a memory. A plain recurrent network forgets early words. The **LSTM** adds three gates that control the memory: what to forget, what to add and what to show. My network reads in both directions (left to right and right to left), so each position knows what came before and after.

### The problem attention solves

A plain LSTM classifier summarises the whole sentence using only its last memory state. Important words in the middle can be weakened on the way. **Attention** looks at the state at every word, gives each one a score, and builds the summary as a weighted average.

```
score_t  = v . tanh(W h_t)              one number per word
alpha_t  = exp(score_t) / sum exp(score)     weights that add up to 1
summary  = sum alpha_t * h_t            what the classifier reads
```

| Symbol | Meaning |
|---|---|
| h_t | LSTM state at word t (both directions, 1,024 numbers) |
| W, v | Small learned layers |
| alpha_t | How much word t counts, between 0 and 1 |

### A tiny example

Sentence: "the film was boring". Suppose the word scores are 0, 0, 0 and 2 (made-up numbers). Then exp gives 1, 1, 1 and 7.39, the total is 10.39, and the weights are about 0.10, 0.10, 0.10 and **0.71**. The summary is mostly the state at "boring", which is what decides the sentiment.

| Model | What the classifier reads |
|---|---|
| LSTM | Only the final state of each direction |
| LSTM + attention | A weighted mix of the states at all words |

## 3. The code

### Attention pooling

```
class AttentionPooling(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.attention = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.Tanh(),
                                       nn.Linear(hidden_dim, 1))

    def forward(self, x, mask=None):                  # x: (batch, words, hidden)
        weights = self.attention(x).squeeze(-1)       # one score per word
        if mask is not None:
            mask = mask[:, :x.size(1)]
            weights = weights.masked_fill(mask == 0, torch.finfo(weights.dtype).min)
        weights = F.softmax(weights, dim=-1).unsqueeze(-1)
        return (x * weights).sum(dim=1)               # weighted average
```

*From `nlp_lab/models/neural.py`. The mask stops empty padding positions from receiving weight.*

### The whole classifier

```
embedded = self.embedding(input_ids)
lengths = attention_mask.sum(dim=1).cpu().clamp(min=1)
packed = pack_padded_sequence(embedded, lengths, batch_first=True, enforce_sorted=False)
packed_output, _ = self.lstm(packed)                  # skips the padding
output, _ = pad_packed_sequence(packed_output, batch_first=True)
pooled = self.attention(output, attention_mask)
logits = self.classifier(pooled)                      # dropout, linear, ReLU, dropout, linear
```

*Shortened from `LSTMWithAttentionClassifier.forward`.*

### The experiment program

`scripts/run_lstm_attention.py` does one run: load the data, add noise to the training labels, build the vocabulary from the training text, train, keep the best epoch and test it. It writes one JSON file with the settings, the validation history of every epoch and the test scores.

```
noisy_train_labels, realized_rate = make_noisy_labels(texts=train_texts, labels=train_labels,
    n_classes=num_classes, noise_type=noise_type, rate=noise_rate, seed=seed)

for epoch in range(epochs):
    for input_ids, attention_mask, labels in train_loader:
        optimizer.zero_grad()
        with torch.amp.autocast("cuda"):              # mixed precision
            loss = cross_entropy(model(input_ids, attention_mask), labels)
        scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update(); scheduler.step()
    ...                                               # validation
    if metrics["macro_f1"] > best_val_f1:             # remember the best epoch
        best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
```

## 4. Experimental setup

| Setting | Value |
|---|---|
| GPU | NVIDIA RTX 4070, 12 GB |
| Software | Python 3.12.16, PyTorch 2.11.0 (CUDA 12.8) |
| Vocabulary | Up to 20,000 words from the training text |
| Maximum length | 256 words |
| Word vector size | 300, learned from the start (no pretrained vectors) |
| LSTM | 2 layers, 512 units per direction, both directions |
| Dropout | 0.3 |
| Optimizer | AdamW, learning rate 0.002, weight decay 0.01 |
| Learning-rate schedule | Linear, with 10% warm-up |
| Batch size / epochs | 16 / 10 |
| Loss | Cross-entropy |
| Model selection | Best validation macro-F1 |
| Seeds | 0 (one run per setting) |

Both models use every setting above. The only difference is the attention layer. In total this is 2 datasets x 2 models x 2 noise levels = **8 training runs**.

## 5. Results

| Model | SST-5 clean | SST-5 20% noise | GoEmotions clean | GoEmotions 20% noise |
|---|---|---|---|---|
| LSTM | 38.6 | 32.9 | 57.6 | 56.5 |
| LSTM + attention | 40.4 | 38.2 | 58.4 | 56.7 |

*Test accuracy: in %, one run (seed 0).*

| Model | SST-5 clean | SST-5 20% noise | GoEmotions clean | GoEmotions 20% noise |
|---|---|---|---|---|
| LSTM | 37.6 | 31.6 | 45.4 | 41.3 |
| LSTM + attention | 39.0 | 34.9 | 44.4 | 41.9 |

*Test macro-f1: in %, one run (seed 0).*

### What noise costs

| Dataset and model | Accuracy clean | Accuracy 20% noise | Change |
|---|---|---|---|
| SST-5, LSTM | 38.6 | 32.9 | -5.7 points |
| SST-5, LSTM + attention | 40.4 | 38.2 | -2.2 points |
| GoEmotions, LSTM | 57.6 | 56.5 | -1.0 points |
| GoEmotions, LSTM + attention | 58.4 | 56.7 | -1.7 points |

## 6. Discussion

- **SST-5 clean:** attention changes accuracy by +1.9 points.
- **SST-5 20% noise:** attention changes accuracy by +5.3 points.
- **GoEmotions clean:** attention changes accuracy by +0.8 points.
- **GoEmotions 20% noise:** attention changes accuracy by +0.2 points.

Each setting was run once, so a difference of one or two points should not be read as a real effect.

Attention is a way of **reading** a sentence better. It does not know whether a label is correct. So it cannot by itself protect against noisy labels: a wrong label still pushes the network in the wrong direction. That is why the next step uses LANE, which changes how much each training example counts.

The scores also depend on the word vectors being learned from scratch on a small dataset. Step 3 uses BERT, which already knows the language before training starts.

## 7. A bug I found and fixed

My first attention runs produced invalid numbers (`NaN`, "not a number"). The cause was a text with no known words: every position was masked with minus infinity, so the softmax divided zero by zero and the error spread to all weights of the model.

```
# before:  weights.masked_fill(mask == 0, float("-inf"))
# after:
weights = weights.masked_fill(mask == 0, torch.finfo(weights.dtype).min)
```

A very large negative **finite** number still gives padding a weight of zero, but stays defined when a whole row is masked. All attention results in this report come from runs made after the fix.

> Lesson: check that the training loss is a real number before trusting any score.

## 8. Limits and how to run it again

- One run per setting, so small differences may be chance.
- No pretrained word vectors.
- Settings were not searched; one reasonable configuration was used for both models.
- Attention weights were not inspected word by word.

```
python scripts/run_lstm_attention.py --dataset sst5 --model lstm_attention
    --noise-rate 0.2 --seed 0 --epochs 10 --batch-size 16 --output result.json
```

*One line, wrapped to fit. Change `--dataset`, `--model` (lstm or lstm_attention), `--noise-rate` and `--seed`.*

# Part B: tutor layer

### B0 Prerequisites
| Term | Plain meaning |
|---|---|
| Softmax | Turns scores into positive numbers that add to 1 |
| Padding | Filler positions that make sentences equally long |
| Mixed precision | 16-bit arithmetic where safe, to go faster |

### B1 Masking worked example
Scores for 3 positions (2, 1, padding). Without a mask padding gets weight. With the padding score set very low: exp(2)=7.39, exp(1)=2.72, padding about 0, weights 0.73, 0.27, 0.00.

### B2 Misconceptions
- "Attention removes noise": it chooses words, not labels.
- "Attention is only for Transformers": here it pools LSTM states.

# Part C: exam kit

### C1 Memorize
The three attention formulas; why a mask is needed; bidirectional LSTM.

### C2 Model answers
**Q1. What problem does attention solve?**
The final state must hold the whole sentence; attention reads all states with weights. Keywords: bottleneck, weighted sum.

**Q2. Write the attention pooling equations.**
score_t = v . tanh(W h_t); alpha = softmax(score); summary = sum alpha_t h_t.

**Q3. Why did NaN appear?**
A row with every position masked by minus infinity gives 0/0 in softmax. Fix: a very large finite negative number.

**Q4. How was the comparison kept fair?**
Same data, noise, seeds and settings; only the attention layer differs.

### C3 True or false
| Statement | Answer |
|---|---|
| Attention weights add up to 1. | True |
| Attention fixes wrong labels. | False |
| The LSTM reads in both directions. | True |

### C4 Cram sheet
BiLSTM 2x512, vectors 300, attention pooling versus final state, 10 epochs, one seed, 0% and 20% noise.

# Back matter

### Comparison
| Model | Strength | Weakness |
|---|---|---|
| LSTM | simpler, fewer weights | one state must hold everything |
| LSTM + attention | looks at every word | no protection against wrong labels |

### Coverage ledger (source files)

| Source | Used in section |
|---|---|
| `nlp_lab/models/neural.py` | 3, 7 |
| `scripts/run_lstm_attention.py` | 3, 4 |
| `results/step2/*.json` | 5, 6 |
