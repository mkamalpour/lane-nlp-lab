# Step 3 — Reproduction

Re-run the full LANE paper protocol (all noise rates, seeds, both datasets) to verify the paper's findings match local results.

This step reuses the evidence from **Step 1**:

- [`docs/step1/BENCHMARK_RESULTS.md`](step1/BENCHMARK_RESULTS.md) — numerical appendix with per-seed results, timing, memory, and evidence provenance
- `scripts/run_cpu_benchmark.py` — matched classifier + LANE benchmark grid (0%, 20%, 40% noise)
- `scripts/run_gpu_lane_pair.py` — GPU BERT vs BERT+LANE paired comparison (SST-5, GTX 1050 Ti)

Run reproduction:

```powershell
# CPU benchmark grid (all datasets, seeds 0-2, noise 0/20/40)
& H:\NLP_cache\env\python.exe scripts/run_cpu_benchmark.py --output "$laneResults\reproduction-cpu.csv"

# GPU BERT vs LANE pair (SST-5, 3 seeds)
foreach ($laneSeed in 0,1,2) {
    & H:\NLP_cache\env-gpu\Scripts\python.exe scripts/run_gpu_lane_pair.py --train-size 2048 --eval-size 0 --batch-size 16 --epochs 3 --fp32 --seed $laneSeed --output "$laneResults\reproduction-gpu-seed-$laneSeed.jsonl"
}
```

Cache root: `H:\NLP_cache` (overridable via `NLP_CACHE_ROOT`).
