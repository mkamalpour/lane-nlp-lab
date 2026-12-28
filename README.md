# NLP Lab

A local lab for **text classification** on any labelled text: sentiment, emotion, topic, spam, toxic comments and similar (one label or several per text). It also searches and clusters unlabelled text. LANE (learning with noisy labels) is one experiment in the lab, next to classical models, neural models, BERT and GenSent.

It does not do translation, summarization, named entity recognition, question answering or text generation.

## Install

```powershell
pip install -e .
```

A CUDA build of PyTorch is needed for the GPU runs. The cache goes to `NLP_CACHE_ROOT` if set, else `H:\NLP_cache` if it exists, else `~/.cache/nlp_lab`.

## Use your own data

One CSV, JSONL or Parquet file, one document per row, with a `text` column and a `label` column. Give at least two classes with three usable rows each. The file is split per class into train, validation and test (seed 42).

```powershell
python scripts/run_cpu_classification.py --datasets mydata.csv
```

```powershell
python scripts/run_cpu_benchmark.py --datasets mydata.csv
```

```powershell
python scripts/run_lstm_attention.py --dataset mydata.csv
```

```powershell
python scripts/run_gpu_lane_pair.py --dataset mydata.csv
```

The last command compares BERT with BERT+LANE and needs a GPU and the `bert-base-uncased` weights. Built-in datasets are used the same way, by name (for example `sst5`, `goemotions`) after `scripts/download_datasets.py`.

## Workbench

```powershell
python app.py
```

Open `http://127.0.0.1:7860`. **Upload your own** loads a file and lets you name the text and label columns. **Dataset audit** reports class counts, blanks, duplicates and split overlap. **Classical baselines** and **LANE experiments** train on clean or noisy labels. **Explore text** searches (TF-IDF cosine similarity) and clusters any labelled or unlabelled file.

## GenSent

`scripts/run_gensent.py` takes CSV or Parquet files with `text` and ordered `label` columns. It needs the NLTK stopwords corpus:

```powershell
python -m nltk.downloader stopwords
```

## Multilabel text (toxic comments)

`scripts/run_toxic_comments.py` handles texts with several 0/1 labels. The defaults are the Jigsaw columns; see [the toxic comment guide](docs/toxic/TOXIC.md).

```powershell
python scripts/run_toxic_comments.py --data mine.csv --text-column text --labels sports politics
```

## Codebase

| Area | Where to start | What it does |
|---|---|---|
| Workbench | [app.py](app.py), [ui/app.py](nlp_lab/ui/app.py) | The entry point configures storage and starts Gradio. The UI manages the selected dataset, displays audits and corruption previews, and calls the classical and LANE training paths. |
| Dataset loading | [datasets.py](nlp_lab/data/datasets.py) | Maps dataset names to source columns and prepared splits. It standardizes text and labels and handles dataset-specific choices such as single-label GoEmotions and Yahoo Answers title-plus-body text. |
| Audits and label noise | [audit.py](nlp_lab/data/audit.py), [noise.py](nlp_lab/data/noise.py) | The audit checks class counts, text length, blanks, repeated text, label conflicts, and split overlap. The noise module applies seeded corruption and reports the realized fraction of changed labels. |
| Classical and neural classifiers | [classic.py](nlp_lab/models/classic.py), [neural.py](nlp_lab/models/neural.py) | The classical path fits TF-IDF from training text and supports validation-based tuning. The neural module defines reusable CNN, RNN, and LSTM classifiers used in the CPU experiments. |
| LANE | [lane.py](nlp_lab/models/lane.py) | Implements mean-embedding and BERT backbones, ordinary cross-entropy, auxiliary label probabilities, per-example margin tracking, and loss reweighting. It also exposes the local ablation variants. |
| Training and results | [trainer.py](nlp_lab/training/trainer.py), [runner.py](nlp_lab/experiments/runner.py) | The trainer supplies shared training and evaluation utilities. The experiment runner defines configurations and saves metrics, predictions, and confusion matrices when available. |
| Command-line workflows | [download_datasets.py](scripts/download_datasets.py), [report_dataset_audit.py](scripts/report_dataset_audit.py), [run_cpu_classification.py](scripts/run_cpu_classification.py), [run_cpu_benchmark.py](scripts/run_cpu_benchmark.py) | Prepare datasets, generate the seven-dataset audit, run standalone TF-IDF suites, or replay the matched classifier and LANE benchmark. |
| Storage | [paths.py](nlp_lab/utils/paths.py) | Defines the cache root and shared dataset, model, temporary-file, and results locations. Set `NLP_CACHE_ROOT` to use a different cache root. |

### How a run works

1. Load a prepared dataset and inspect its splits. The audit compares normalized text keys to flag possible duplicates and overlap.
2. Select a corruption method, rate, and seed. The run changes training labels only and tracks both the requested rate and the fraction that actually changed.
3. Fit the selected classifier. The classical path fits TF-IDF on training text. The LANE path builds the selected encoder and tracks margins during training. When enabled, tuning or checkpoint selection uses validation data.
4. Evaluate on the held-out test split. Results include accuracy, macro-F1, and weighted F1. The matched CPU benchmark writes per-run metrics, timing, and available noise-detection diagnostics to the cache.

## Experiment documentation

- [GenSent reproduction](docs/gensent/GENSENT.md) covers the cached sentiment datasets, genetic ensemble workflow, and lightweight and full run settings.

- [Toxic comment classification](docs/toxic/TOXIC.md) covers the multilabel FastText/BiLSTM/attention study.
- [Assignment report](docs/step1/REPORT.md) explains the findings and how the local study relates to the LANE paper.
- [Benchmark results](docs/step1/BENCHMARK_RESULTS.md) contains the measured CPU and CUDA results and the historical evidence index.
- [Seven-dataset analysis](docs/step1/DATASET_ANALYSIS.md) reports class distributions, text length, and quality for every prepared split.
- [LSTM + Attention report](docs/step2/LSTM_ATTENTION_REPORT.md) covers the teacher's Step 2 assignment (LSTM with Attention on the same LANE task).
- [LANE test report](docs/step3/README.md) covers Step 3: BERT against BERT with LANE, at small scale.
- [Setup guide](docs/SETUP.md) covers the Windows environment and cache layout.
