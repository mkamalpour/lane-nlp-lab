# NLP Lab setup

Paths under `H:\NLP_cache` below belong to the first PC (GTX 1050 Ti). On another machine set `NLP_CACHE_ROOT` to any folder and use your own Python with a CUDA build of PyTorch. The GenSent full runs and the toxic comment study were run later on an RTX 4070 (12 GB).

The Windows workbench environment at `H:\NLP_cache\env` uses Python 3.11, Gradio 5.50, and CPU PyTorch 2.15. The experiment environment at `H:\NLP_cache\env-gpu` uses PyTorch 2.5.1+cu121 and completed training on the GTX 1050 Ti with 4 GB VRAM and driver 546.17.

## Workbench

```powershell
& H:\NLP_cache\env\python.exe app.py
& H:\NLP_cache\env\python.exe scripts/run_cpu_classification.py --help
```

Open http://127.0.0.1:7860. Load the selected split in Dataset Audit, then use Noise Preview to check the changes before training. Classical baselines use the CPU. Use the same dataset, noise settings, and seed when comparing runs.

To open the workbench with CUDA, set the cache variables in the next section and launch with the GPU Python.

```powershell
& H:\NLP_cache\env-gpu\Scripts\python.exe -B app.py
```

In the LANE tab, the device selector shows the detected GPU when CUDA is available. The BERT option switches to one epoch, a batch size of 16, a 48-token limit, FP32, and the top two trainable BERT layers. Lower the batch size if VRAM is tight. The bag-of-words option supports CPU and CUDA. The result summary identifies the device, seed, and realized noise.

| Path | Purpose |
|---|---|
| nlp_lab/data | Cached dataset adapters, diagnostics and noise injection |
| nlp_lab/models | TF-IDF classifiers, reusable CNN/RNN models and the LANE training path |
| nlp_lab/training | Shared training utilities and evaluation metrics |
| nlp_lab/experiments | Run metadata and result tracking |
| nlp_lab/ui | Gradio workbench |
| H:\NLP_cache\dataset | Original supplied archives |
| H:\NLP_cache\datasets | Prepared splits and Hugging Face dataset downloads |
| H:\NLP_cache\huggingface | BERT weights and tokenizer |
| H:\NLP_cache\results | Generated classic and programmatic experiment results, plus archived CSVs |

Normal audit and training runs read the prepared Parquet splits under `datasets`. The downloader can also create intermediate Arrow files in `datasets\hf_cache`. Those can be cleared after checking that the corresponding prepared splits exist. Keep `hf_cache\downloads` for offline source recovery, and keep `huggingface\hub` for the BERT weights. The separate `temp\pip` cache holds re-downloadable installers.

The original Word assignment report is archived under `H:\NLP_cache\results\legacy-assignment`. The four Markdown documents in this repository are the current report packet.

## Prepare datasets

The downloader defaults to SST-5 and GoEmotions. It reuses existing prepared copies. Specify dataset names to prepare a different selection.

```powershell
& H:\NLP_cache\env\python.exe -B scripts/download_datasets.py sst5 goemotions
```

See [REPORT.md](step1/REPORT.md) for the assignment results, methodology and limits.
See [DATASET_ANALYSIS.md](step1/DATASET_ANALYSIS.md) for the complete current cache audit. To regenerate it, run the following from the repository root.

```powershell
& H:\NLP_cache\env\python.exe -B scripts/report_dataset_audit.py
```

The [historical evidence](step1/BENCHMARK_RESULTS.md#historical-evidence) records where to retrieve the original CPU pilot recipe and assignment tables.

## Replay the current benchmarks

Run from the repository root with fresh output filenames. The explicit Hugging Face paths keep this run on the cached model even if the shell has a different default.

```powershell
$env:NLP_CACHE_ROOT = 'H:\NLP_cache'
$env:HF_HOME = 'H:\NLP_cache\huggingface'
$env:HF_HUB_CACHE = 'H:\NLP_cache\huggingface\hub'
$env:HF_HUB_OFFLINE = '1'

$laneCpu = 'H:\NLP_cache\env\python.exe'
$laneGpu = 'H:\NLP_cache\env-gpu\Scripts\python.exe'
$laneResults = 'H:\NLP_cache\results'

& $laneCpu -B scripts/run_cpu_benchmark.py --classical-only --train-size 0 --output "$laneResults\classical-full-replay.csv"
& $laneGpu -B scripts/run_cpu_benchmark.py --device cuda --neural-only --neural-models cnn rnn lstm --output "$laneResults\neural-gpu-4096-replay.csv"
& $laneGpu -B scripts/run_gpu_lane_pair.py --train-size 0 --eval-size 0 --batch-size 16 --fp32 --output "$laneResults\sst5-gpu-pair-full-replay.jsonl"
```

The neural comparison defaults to 4,096 training rows, three epochs, seeds 0–2, and 0%, 20%, and 40% requested label noise. The BERT command uses 20% requested noise and one epoch by default. Run one GPU job at a time. See the [benchmark appendix](step1/BENCHMARK_RESULTS.md) for the numerical results and exact evidence files.

To replay the three-seed SST-5 comparison, use the same environment variables and run each pair sequentially.

```powershell
foreach ($laneSeed in 0,1,2) {
    & $laneGpu -B scripts/run_gpu_lane_pair.py --train-size 2048 --eval-size 0 --batch-size 16 --epochs 3 --fp32 --seed $laneSeed --output "$laneResults\sst5-gpu-paired-3epoch-replay-seed-$laneSeed.jsonl"
    if ($LASTEXITCODE -ne 0) { throw "SST-5 pair failed for seed $laneSeed" }
}
```

Replay the CPU matched classifier and LANE ablation grid with the same CPU Python. Omit `--train-size` for the original 4,096-row grid or set `--train-size 8000` for the larger supplementary grid.

```powershell
& $laneCpu -B scripts/run_cpu_benchmark.py --output "$laneResults\matched-cpu-replay.csv"
```
