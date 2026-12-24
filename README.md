# NLP Lab

A local NLP workbench for exploring text corpora, comparing classifiers, and reproducing sentiment and label-noise experiments.

## Run locally

```powershell
& H:\NLP_cache\env\python.exe app.py
```

Open `http://127.0.0.1:7860`. The app uses the prepared datasets and model caches under `H:\NLP_cache`.

In **Dataset**, choose **Upload your own** to classify text from a CSV, JSONL, or Parquet file. In **Dataset audit**, enter the names of the text and label columns, then click **Load and audit dataset**. Each row represents one document with one class label. Provide at least two classes with three usable rows each. The app skips blank text or labels and uses the split seed to put examples of each class in training, validation, and test. Review the overlap audit before interpreting scores, especially when documents repeat across rows.

Use **Classical baselines** for TF-IDF classification. Training starts with 0% added label noise. Increase it to compare robustness under noise or use the **LANE experiments** tab to compare training objectives.

Use **Explore text** with a labeled or unlabeled CSV, JSONL, or Parquet file. Select its text column and build the index. Search ranks up to ten matching rows by TF-IDF cosine similarity. Clustering summarizes document groups with their sizes, top terms, and a representative document. Search uses word overlap, and cluster IDs are exploratory.

The current workflows cover corpus search, clustering, single-label text classification, sentiment ensembles, and label-noise experiments. Named entity recognition, translation, summarization, and text generation are outside the current workflow set.

For the CUDA workbench, use the [GPU launch and cache settings](docs/SETUP.md#workbench).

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

- [Assignment report](docs/step1/REPORT.md) explains the findings and how the local study relates to the LANE paper.
- [Benchmark results](docs/step1/BENCHMARK_RESULTS.md) contains the measured CPU and CUDA results and the historical evidence index.
- [Seven-dataset analysis](docs/step1/DATASET_ANALYSIS.md) reports class distributions, text length, and quality for every prepared split.
- [LSTM + Attention report](docs/step2/LSTM_ATTENTION_REPORT.md) covers the teacher's Step 2 assignment (LSTM with Attention on the same LANE task).
- [LANE test report](docs/step3/README.md) covers Step 3: BERT against BERT with LANE, at small scale.
- [Setup guide](docs/SETUP.md) covers the Windows environment and cache layout.
