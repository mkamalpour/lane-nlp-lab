# LANE Lab setup

The Windows environment is at H:\Lane_cache\env. The environment used to verify this workbench has Gradio 5.50 and CPU PyTorch 2.15. The archived assignment used Python 3.11. The PC has a GTX 1050 Ti with 4 GB VRAM and the tested environment runs on CPU.

```powershell
& H:\Lane_cache\env\python.exe app.py
& H:\Lane_cache\env\python.exe scripts/run_cpu_classification.py --help
```

Open http://127.0.0.1:7860. Dataset Audit profiles the selected cached data. Use the same dataset, noise settings and seed across Classic and LANE when comparing runs. The CPU LANE backbone is a trainable mean-pooled embedding model. BERT is also selectable and has passed a toy offline smoke test.

| Path | Purpose |
|---|---|
| lane_lab/data | Cached dataset adapters, diagnostics and noise injection |
| lane_lab/models | TF-IDF classifiers, reusable CNN/RNN models and the LANE training path |
| lane_lab/training | Shared training utilities and evaluation metrics |
| lane_lab/experiments | Run metadata and result tracking |
| lane_lab/ui | Gradio workbench |
| H:\Lane_cache\dataset | Original supplied archives |
| H:\Lane_cache\datasets | Prepared splits and Hugging Face dataset downloads |
| H:\Lane_cache\huggingface | BERT weights and tokenizer |
| H:\Lane_cache\results | Generated classic and programmatic experiment results, plus archived CSVs |

See [REPORT.md](REPORT.md) for the assignment results, methodology and limits.
See [DATASET_ANALYSIS.md](DATASET_ANALYSIS.md) for the complete current cache audit. To regenerate it, run the following from the repository root.

```powershell
& H:\Lane_cache\env\python.exe -B scripts/report_dataset_audit.py
```

Use [CPU_PILOT.md](CPU_PILOT.md) to replay the six CNN, RNN and LSTM runs with two CPU threads.
Use [CPU_BENCHMARK.md](CPU_BENCHMARK.md) for the matched classifier and LANE ablation benchmark.
