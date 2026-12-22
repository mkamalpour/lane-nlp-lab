# LSTM with Attention — LANE Noisy-Label Classification

Assignment: Apply an **LSTM with Attention mechanism** to the text classification task
associated with the LANE research paper ("Learning with Noisy Labels Using Label-Aware
Margins"), building on the previous LANE assignment.

## What was done

Trained an **LSTM-with-Attention** classifier on the same datasets and noisy-label
setup used in the LANE paper study:

- **Datasets:** SST-5 (5-class sentiment) and GoEmotions (single-label emotion)
- **Noise:** seeded label shuffling (`paper_shuffle`) applied to training labels only,
  at 0%, 20%, and 40% requested noise rates — matching the LANE paper protocol
- **Models compared:**
  - LSTM + Attention (new — this assignment)
  - Plain LSTM (baseline, final hidden state only)
  - Cross-entropy (CE) baseline from the LANE assignment
- **Hardware:** GPU (GTX 1050 Ti) with mixed precision; CPU fallback

## How LSTM+Attention differs from the previous LSTM

The previous LANE assignment used an LSTM (via `RNNClassifier` with `rnn_type="lstm"`)
that only looks at the **final hidden state** — the whole sentence is compressed into
one vector at the last timestep before classification.

The new `LSTMWithAttentionClassifier` (`nlp_lab/models/neural.py`) processes the full
sequence with a bidirectional LSTM, then applies **attention pooling** over every
timestep's hidden state. This learns to weight important words (e.g. negations like
"not", intensifiers like "very") more heavily before the classification layer.

## Results

Results are saved per-run under `H:\NLP_cache\results\` as JSON files
(`lstm_attention_<dataset>_<model>_noise<rate>_seed<seed>.json`).

Each run records:
- Requested vs. realized noise rate
- Per-epoch training/validation loss and macro-F1
- Best validation macro-F1
- Test accuracy, macro-F1, and weighted F1
- Device used (CUDA/CPU)

## How to run

```powershell
# SST-5, LSTM+Attention, 20% noise, seed 0
& H:\NLP_cache\env\python.exe scripts/run_lstm_attention.py `
  --dataset sst5 --model lstm_attention --noise-rate 0.2 --seed 0 --epochs 10

# GoEmotions, LSTM+Attention, 20% noise, seed 0
& H:\NLP_cache\env\python.exe scripts/run_lstm_attention.py `
  --dataset goemotions --model lstm_attention --noise-rate 0.2 --seed 0 --epochs 10

# Compare against plain LSTM (no attention) on same settings
& H:\NLP_cache\env\python.exe scripts/run_lstm_attention.py `
  --dataset sst5 --model lstm --noise-rate 0.2 --seed 0 --epochs 10
```

## Files

- `nlp_lab/models/neural.py` — `LSTMWithAttentionClassifier` class + factory registration
  as `model_type="lstm_attention"`
- `scripts/run_lstm_attention.py` — training script for the assignment
- `docs/step2/LSTM_ATTENTION_REPORT.md` — this report
