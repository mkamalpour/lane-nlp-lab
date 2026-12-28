# NLP Lab — Project Structure & Code Responsibility Map

## Overview

`nlp_lab` is a local text-classification lab for built-in datasets or your own `text`/`label` files (see [README](README.md)). Its experiments are kept apart: classical and neural baselines, LSTM with attention, LANE noisy-label learning ("Learning with Noisy Labels Using Label-Aware Margins"), GenSent and multilabel toxic comment classification. The course work is split into Steps 1-3. Paths under `H:\NLP_cache` below are the original machine's; use your own Python and cache.

## Directory layout

```
nlp_lab/                          # Project root (renamed from lane_lab)
├── app.py                          # Gradio workbench entry point (port 7860)
├── pyproject.toml                  # Package config (name: nlp-lab, v1.0.0)
├── README.md                       # Overview + how to run
├── nlp_lab/                        # Python package
│   ├── __init__.py                 # Public API exports + version 1.0.0
│   ├── data/
│   │   ├── __init__.py
│   │   ├── datasets.py             # load_dataset_splits, download_dataset, LANE_DATASETS
│   │   ├── audit.py                # audit_splits (class counts, blanks, duplicates, overlap)
│   │   ├── noise.py                # make_noisy_labels (symmetric, paper_shuffle, ordinal, centroid, asymmetric, emotion_wheel)
│   │   └── local.py                # load_local_splits (CSV/JSONL/Parquet upload)
│   ├── models/
│   │   ├── __init__.py
│   │   ├── classic.py              # TF-IDF + NB/LR/SVM/RF/XGBoost/LightGBM/CatBoost
│   │   ├── neural.py               # RNN/LSTM/GRU/CNN/MLP/Self-Attention + LSTMWithAttentionClassifier
│   │   ├── lane.py                 # LANE (label-aware noisy-label) variants + trainer
│   │   ├── corpus.py               # index/search/cluster corpus (TF-IDF cosine)
│   │   └── __init__.py
│   ├── training/
│   │   ├── __init__.py
│   │   └── trainer.py              # TrainingConfig, Trainer, EarlyStopping, metrics, device
│   ├── experiments/
│   │   ├── __init__.py
│   │   └── runner.py               # ExperimentConfig, ExperimentRunner, result tracking
│   └── utils/
│       ├── __init__.py
│       ├── cache.py                # CacheManager (dedup xxhash, compression zstd/gzip/lz4, LRU, prefetch)
│       └── paths.py                # CACHE_ROOT: NLP_CACHE_ROOT, else H:/NLP_cache, else ~/.cache/nlp_lab
├── scripts/                        # Command-line entry points
│   ├── download_datasets.py        # Download/prepare datasets into cache
│   ├── prepare_gensent_data.py     # Prepare GenSent source files (SemEval, SST)
│   ├── report_dataset_audit.py     # Generate Markdown audit for 7 prepared datasets
│   ├── run_cpu_classification.py   # Classic ML experiments (clean + noise)
│   ├── run_cpu_benchmark.py        # Matched classifier + LANE benchmark grid (0/20/40% noise)
│   ├── run_gpu_lane_pair.py        # GPU BERT vs BERT+LANE paired comparison (SST-5, GoEmotions)
│   ├── run_gensent.py              # GenSent classifier pool + genetic ensemble
│   ├── run_toxic_comments.py       # Multilabel: FastText + CNN/LSTM/BiGRU/BiLSTM/attention
│   └── run_lstm_attention.py       # Step 2: LSTM+Attention on LANE task (new)
├── docs/                           # Documentation (split by step, not mixed)
│   ├── SETUP.md                    # Windows env, cache layout, replay commands
│   ├── step1/                      # Step 1: Dataset analysis + classical + deep learning classification
│   │   ├── REPORT.md               # Main report: LANE study scope, findings, code responsibility map
│   │   ├── DATASET_ANALYSIS.md     # 7-cataset inventory: rows, labels, lengths, duplicates, conflicts
│   │   └── BENCHMARK_RESULTS.md    # Scoreboard: TF-IDF/neural/LANE results per dataset, seed, noise rate
│   ├── step2/                      # Step 2: LSTM with Attention (teacher's new assignment)
│   │   └── LSTM_ATTENTION_REPORT.md# Report for LSTM+Attention experiment
│   ├── step3/                      # Step 3: small-scale LANE vs BERT test
│   │   └── README.md               # Step 3 report
│   ├── toxic/TOXIC.md              # Multilabel toxic comment study
│   └── gensent/                    # Separate track: GenSent classifier pool + genetic ensemble
│       └── GENSENT.md              # GenSent reproduction on SemEval/SST-2/SST-5
└── H:\NLP_cache\                   # Shared cache (not in repo, configured via NLP_CACHE_ROOT)
    ├── datasets/                   # Prepared splits (Parquet)
    ├── models/                     # Cached models
    ├── results/                    # Experiment results (JSON/CSV)
    ├── temp/                       # Temporary files
    ├── objects/                    # Deduplicated cache objects (checksum-named)
    ├── huggingface/                # HF hub cache (BERT weights/tokenizer)
    └── torch/                      # Torch model cache
```

## Code responsibility map (which file does what)

| Assignment step | What it covers | Responsible code files | Responsible docs |
|-----------------|----------------|------------------------|------------------|
| **Step 1** — Dataset analysis | Analyze all 7 cached datasets: row counts, labels, text lengths, blank/missing labels, duplicates, conflicts, overlap across splits | `nlp_lab/data/audit.py`, `nlp_lab/data/datasets.py`, `scripts/report_dataset_audit.py` | `docs/step1/DATASET_ANALYSIS.md` |
| **Step 1** — Classical classification | TF-IDF vectorized classic ML: Naive Bayes, Logistic Regression, Linear SVM, SGD SVM, KNN, Decision Tree, Random Forest, XGBoost, LightGBM, CatBoost (clean 0% noise + noisy 20%/40%) | `nlp_lab/models/classic.py`, `scripts/run_cpu_classification.py` | `docs/step1/BENCHMARK_RESULTS.md` |
| **Step 1** — Deep learning classification | Neural models: RNN, LSTM, GRU, CNN, MLP, Self-Attention (clean + noise) | `nlp_lab/models/neural.py`, `scripts/run_cpu_benchmark.py`, `scripts/run_gpu_lane_pair.py` | `docs/step1/BENCHMARK_RESULTS.md` |
| **Step 1** — LANE noisy-label method | Label-Aware Noise Elimination: margin tracking, auxiliary classifier, label-aware weighting, contrastive loss. Variants: lane, lane_sim, lane_alm, aum_drop, ce | `nlp_lab/models/lane.py`, `nlp_lab/training/trainer.py` | `docs/step1/REPORT.md`, `docs/step1/BENCHMARK_RESULTS.md` |
| **Step 1** — Data loading & noise | `load_dataset_splits()` (SST-5, GoEmotions, etc.), `make_noisy_labels()` (paper_shuffle, symmetric, ordinal, centroid, asymmetric, emotion_wheel) | `nlp_lab/data/datasets.py`, `nlp_lab/data/noise.py` | `docs/step1/DATASET_ANALYSIS.md` |
| **Step 1** — Cache | Smart cache: xxhash dedup, zstd/gzip/lz4 compression, LRU eviction, prefetch, 100 GB cap. Root: `H:\NLP_cache` | `nlp_lab/utils/cache.py`, `nlp_lab/utils/paths.py` | `docs/SETUP.md` |
| **Step 2** — LSTM + Attention | Bidirectional LSTM + attention pooling over timesteps. Classifies using attention-weighted word importance, not just final hidden state | `nlp_lab/models/neural.py` (`LSTMWithAttentionClassifier`, `model_type="lstm_attention"`), `scripts/run_lstm_attention.py` | `docs/step2/LSTM_ATTENTION_REPORT.md` |
| **Step 3** — LANE test | Small-scale BERT vs BERT+LANE on SST-5 and GoEmotions (not the full paper protocol) | `scripts/run_cpu_benchmark.py`, `scripts/run_gpu_lane_pair.py` | `docs/step3/README.md` |
| **GenSent** (separate track) | Classifier pool + genetic ensemble on SemEval 2016/2017, SST-2, SST-5 | `scripts/run_gensent.py`, `scripts/prepare_gensent_data.py` | `docs/gensent/GENSENT.md` |

| **Toxic comments** (separate track) | Multilabel FastText + recurrent models with attention on Jigsaw | `scripts/run_toxic_comments.py` | `docs/toxic/TOXIC.md` |

## Key distinction: LSTM vs LSTM+Attention

- **Plain LSTM** (`RNNClassifier` with `rnn_type="lstm"`): uses only the **final hidden state** — the whole sentence is compressed into one vector at the last timestep.
- **LSTM+Attention** (`LSTMWithAttentionClassifier`, new for Step 2): processes the full sequence with a bidirectional LSTM, then applies **attention pooling** over every timestep to weight important words (negations, intensifiers) before classification.

## How to run each step

```powershell
# Step 1 — Dataset analysis (clean, 0% noise)
& H:\NLP_cache\env\python.exe scripts/report_dataset_audit.py

# Step 1 — Classical classification (clean + noise)
& H:\NLP_cache\env\python.exe scripts/run_cpu_classification.py --noise 0.0 0.2 0.4

# Step 1 — Deep learning + LANE benchmark
& H:\NLP_cache\env\python.exe scripts/run_cpu_benchmark.py

# Step 2 — LSTM+Attention (teacher's assignment)
& H:\NLP_cache\env\python.exe scripts/run_lstm_attention.py --dataset sst5 --model lstm_attention --noise-rate 0.2 --seed 0

# Step 3 — Reproduction (GPU)
& H:\NLP_cache\env-gpu\Scripts\python.exe scripts/run_gpu_lane_pair.py --train-size 0 --eval-size 0

# Launch workbench
& H:\NLP_cache\env\python.exe app.py   # http://127.0.0.1:7860
```

## Cache

Default root: `H:\NLP_cache` (exists: datasets, env, env-gpu, huggingface, results, temp). Override with `NLP_CACHE_ROOT` environment variable.

## GenSent (separate, not mixed with LANE)

`docs/gensent/GENSENT.md` — independent classifier pool + genetic ensemble track on SemEval tweet sentiment and SST movie reviews. Do not confuse with LANE noisy-label work.
