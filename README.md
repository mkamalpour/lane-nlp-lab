# LANE Lab

Run reproducible text classification experiments on noisy labels. This NLP assignment project implements the main ideas from [LANE: Learning with Noisy Labels Using Label-Aware Margins](https://openreview.net/pdf?id=PuayLKdrFz) by Tiberiu Sosea and Cornelia Caragea, ICLR 2026.

## Run when your environment is ready

Use Python 3.11 or 3.12. From this folder, install `requirements.txt` into your chosen environment, then start the app with `python app.py`. Open http://127.0.0.1:7860. Transformer models download weights on first use unless they are already cached.

On the Windows machine set up with the Conda environment at `H:\Lane_cache\env`, run `powershell -NoProfile -ExecutionPolicy Bypass -File .\run_lane.ps1` from the project root. The launcher uses the model cache on H: and places Gradio temporary files under the system temporary directory. Pass `cli` followed by CLI arguments to use the same environment for command-line runs. The built-in demo with the bag-of-words backbone runs on CPU without downloading model weights.

| Dataset | Input | Treatment |
| --- | --- | --- |
| Demo | Built in | Synthetic text for a quick CPU check |
| SST-5 | `SST-5.zip` | Five sentiment classes with the supplied train, dev, and test JSONL splits |
| GoEmotions | `go_emotions.zip` | Supplied simplified Parquet splits, keeping exactly one label per example |
| Custom CSV | Text and label columns | Seeded split that reserves a training example per class |

Choose either ZIP in the app, paste its local path, or put it under `data/` at the project root. Keep it zipped. Dataset archives and generated results are Git-ignored.

## Assignment workflow

1. **Dataset.** Start with the demo or load SST-5. Review split sizes, training label counts, and sample text.
2. **Training noise.** Preview the exact corruption that a single neural run uses. The paper's shuffle selects a subset and permutes labels within it. A label can stay the same, so the selected percentage and observed change rate can differ. Held-out labels stay as supplied.
3. **Classic baselines.** Run TF-IDF models at `0, 0.1, 0.2, 0.4` with seeds `0, 1, 2`. Hyperparameter selection uses validation macro-F1. The export includes accuracy, macro-F1, weighted F1, and confusion counts.
4. **LANE training.** Train a single CE or LANE run and inspect validation progress, training weights, and the selected model's test confusion matrix.
5. **Comparisons.** Compare CE, local LANE, and one project variation using the same splits, encoder, noise seeds and model seeds. Run paper-style shuffle at `0, 0.2, 0.4`. Use five seeds and the full splits for a paper-oriented comparison, or record the limits and seeds used for an exploratory sweep.
6. **Export.** Download a Markdown report, figures, run settings, metrics, confusion data, source fingerprint and split membership. Add your interpretation and assignment discussion.

## Compare with the paper

The project shows the authors' reported means and standard deviations from Tables 2, 3, and 7 beside local results. SST-5 uses **accuracy** and GoEmotions uses **weighted F1** for that comparison. The course exercise separately reports macro-F1. Results in the 20% and 40% paper rows use the requested shuffle rates. Differences from published scores are descriptive and depend on the local backbone, data limits, augmentation, and seed count. The centroid variation estimates training similarities from the labels observed after corruption.

The local method implements the signed label-aware margin, per-example ALM, Gaussian reweighting, auxiliary classifier and label-aware supervised contrastive objective. It uses mean-reduced losses, a normalized projection and configurable temperature, a similarity floor, and deletion/swap augmentation. The paper used two BERT-base encoders and synonym replacement, SwitchOut, and backtranslation. Selecting BERT here retains the local choices. The simplified AUM baseline uses a zero-margin cutoff. GoEmotions uses the single-label subset from the supplied archive. The paper benchmarks ten datasets and more baselines. This app covers the two supplied archives and its listed baselines and variations.

The [authors' linked repository](https://github.com/tsosea2/Label-Aware-Noise-Elimination) was empty when checked. Treat this project as a local implementation for comparison and document any differences in the report.

## Command line

```powershell
python run_cli.py --dataset "SST-5 (zip)" --path "data/SST-5.zip" --noise paper_shuffle --rates 0 0.2 0.4 --seeds 0 1 2 3 4 --backbone bert-base-uncased
```

The default CLI output is `results/cli_results.csv`, with a separate paper-comparison CSV for the two paper datasets.

### Assignment runs

The **Assignment** tab loads either archive, displays hardware availability and local saved-run counts, and downloads the report. To run both supplied datasets from PowerShell, use the same launcher:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\run_lane.ps1 assignment classic
powershell -NoProfile -ExecutionPolicy Bypass -File .\run_lane.ps1 assignment classic-extra
powershell -NoProfile -ExecutionPolicy Bypass -File .\run_lane.ps1 assignment classic-shuffle
powershell -NoProfile -ExecutionPolicy Bypass -File .\run_lane.ps1 assignment bow
powershell -NoProfile -ExecutionPolicy Bypass -File .\run_lane.ps1 assignment wheel
powershell -NoProfile -ExecutionPolicy Bypass -File .\run_lane.ps1 assignment bert
powershell -NoProfile -ExecutionPolicy Bypass -File .\run_lane.ps1 assignment report
```

The classic suites cover all six supported classifiers. The bag-of-words and wheel suites use full data, and the BERT suite uses a 128-example cap on each split. Suite runs resume from completed results in `results/`. Parallel workers need separate `--shard` values and disjoint seeds. The report command refreshes the saved-run summary in the [compact assignment report](LANE_ASSIGNMENT_REPORT.md) and the detailed tables in the [evidence appendix](LANE_ASSIGNMENT_EVIDENCE.md).

On a CUDA host that can fit two BERT-base encoders, `assignment bert-full --device cuda` runs the full-split CE, Gaussian LANE and sigmoid LANE sweep at 0%, 20% and 40% requested training shuffle across five seeds. It checkpoints each run and uses historical ALM statistics. The lab augmentations still differ from the paper's, so the resulting table reports local BERT fine-tuning.

The `assignment classic-quick` suite runs the shorter GoEmotions supplement at 20% noise with one seed and fixed settings. The report lists it separately from the multi-seed grid.
