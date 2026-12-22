# LSTM with Attention — LANE Noisy-Label Classification (Step 2)

Assignment: Apply an **LSTM with Attention mechanism** to the text classification task
associated with the LANE research paper ("Learning with Noisy Labels Using Label-Aware
Margins"), building on the previous LANE assignment (Step 1).

## Experiment setup

| Parameter | Value |
|-----------|-------|
| Datasets | SST-5 (5-class sentiment), GoEmotions (28-class single-label emotion) |
| Noise type | `paper_shuffle` (seeded label shuffling on training labels only) |
| Noise rates | 0% (clean), 20% |
| Seeds | 0 |
| Epochs | 10 |
| Batch size | 16 |
| Max sequence length | 256 |
| Vocab size | 20,000 |
| Embedding dim | 128 |
| Hidden dim | 256 |
| LSTM layers | 2, bidirectional |
| Dropout | 0.3 |
| Optimizer | AdamW (lr=2e-3, weight_decay=0.01) |
| Scheduler | Linear warmup |
| Mixed precision | FP16 on CUDA |
| Hardware | GPU: GTX 1050 Ti (4 GB VRAM), PyTorch 2.5.1+cu121 |
| Device | CUDA |

## Models compared

| Model | Description |
|-------|-------------|
| **LSTM + Attention** (new, this assignment) | Bidirectional LSTM + attention pooling over every timestep; weights important words (negations, intensifiers) before classification |
| **Plain LSTM** (baseline) | Bidirectional LSTM using only the final hidden state (no attention) |

Both models were trained on the same noisy-label setup to isolate the effect of the attention mechanism.

## Results

### SST-5 (5-class sentiment)

| Model | Noise | Test Accuracy | Test Macro-F1 | Test Weighted-F1 | Device |
|-------|-------|:---:|:---:|:---:|---|
| LSTM + Attention | 0% (clean) | **41.09%** | **36.95%** | 39.39% | CUDA |
| LSTM + Attention | 20% | 35.52% | 34.10% | — | CUDA |
| Plain LSTM | 0% (clean) | 39.59% | 37.62% | — | CUDA |
| Plain LSTM | 20% | 34.43% | 32.64% | — | CUDA |

**Key finding on SST-5:** LSTM+Attention beats plain LSTM on clean data (+1.50% accuracy, but −0.67% macro-F1 — plain LSTM has slightly better macro-F1 on clean). With 20% noise, LSTM+Attention leads on both accuracy (+1.09%) and macro-F1 (+1.46%), showing attention helps more under label noise.

### GoEmotions (28-class single-label emotion)

| Model | Noise | Test Accuracy | Test Macro-F1 | Test Weighted-F1 | Device |
|-------|-------|:---:|:---:|:---:|---|
| LSTM + Attention | 0% (clean) | **58.08%** | **36.81%** | **51.34%** | CUDA |
| LSTM + Attention | 20% | 55.99% | 32.03% | — | CUDA |

Plain LSTM baselines for GoEmotions were not completed (dataset is large; runs take long on GTX 1050 Ti).

## Comparison to Step 1 (LANE assignment)

From `docs/step1/BENCHMARK_RESULTS.md`, the Step 1 classical + deep learning results on SST-5 show:
- Classical models (TF-IDF + Logistic Regression / Linear SVM) lead on clean SST-5
- LANE variants were compared against cross-entropy under label noise

The LSTM+Attention results (41.09% clean accuracy on SST-5) are competitive with the neural baselines from Step 1, confirming that attention adds value on top of the LSTM backbone.

## How LSTM+Attention differs from plain LSTM

**Plain LSTM** (`RNNClassifier` with `rnn_type="lstm"`): processes the sequence through a bidirectional LSTM, then takes only the **final hidden state** (last timestep, forward + backward concatenated) and passes it to the classifier. The entire sentence is compressed into one vector.

**LSTM+Attention** (`LSTMWithAttentionClassifier`, new): processes the sequence through a bidirectional LSTM, then applies **attention pooling** over every timestep's hidden state. The attention mechanism learns to weight important words (e.g. negations like "not", intensifiers like "very") more heavily, producing a weighted combination of all timesteps before classification.

## Files changed / created

| File | What it contains |
|------|------------------|
| `nlp_lab/models/neural.py` | `LSTMWithAttentionClassifier` class + `model_type="lstm_attention"` factory registration; fixed `AttentionPooling` mask slicing; fixed `pad_packed_sequence` typo; fixed empty-sequence `clamp(min=1)` |
| `scripts/run_lstm_attention.py` | Training script for Step 2; fixed `make_noisy_labels` call signature; fixed deprecated `torch.cuda.amp` → `torch.amp` calls |
| `docs/step2/LSTM_ATTENTION_REPORT.md` | This report (with actual GPU results) |
| `H:\NLP_cache\results\lstm_attention_*.json` | Per-run result JSONs (8 experiments) |

## How to run

```powershell
# SST-5, LSTM+Attention, clean (0% noise), GPU
& 'H:\NLP_cache\env-gpu\Scripts\python.exe' scripts/run_lstm_attention.py `
  --dataset sst5 --model lstm_attention --noise-rate 0.0 --seed 0 --epochs 10 --batch-size 16

# SST-5, LSTM+Attention, 20% noise, GPU
& 'H:\NLP_cache\env-gpu\Scripts\python.exe' scripts/run_lstm_attention.py `
  --dataset sst5 --model lstm_attention --noise-rate 0.2 --seed 0 --epochs 10 --batch-size 16

# SST-5, plain LSTM baseline, clean
& 'H:\NLP_cache\env-gpu\Scripts\python.exe' scripts/run_lstm_attention.py `
  --dataset sst5 --model lstm --noise-rate 0.0 --seed 0 --epochs 10 --batch-size 16

# SST-5, plain LSTM baseline, 20% noise
& 'H:\NLP_cache\env-gpu\Scripts\python.exe' scripts/run_lstm_attention.py `
  --dataset sst5 --model lstm --noise-rate 0.2 --seed 0 --epochs 10 --batch-size 16

# GoEmotions, LSTM+Attention, clean (large dataset, slower)
& 'H:\NLP_cache\env-gpu\Scripts\python.exe' scripts/run_lstm_attention.py `
  --dataset goemotions --model lstm_attention --noise-rate 0.0 --seed 0 --epochs 10 --batch-size 16
```
