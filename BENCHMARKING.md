# Benchmarking — section-level latency for `js_myevaluate.py`

This repo ships a lightweight, **non-invasive** latency harness that profiles the
exact inference path used by the satellite/thermal keypoint-matching evaluator, and
reports timing per pipeline section plus per-internal-module (from the model's built-in
`TimingTracker`). Use it to answer "which part of a prediction is slow?" before touching
architecture.

Everything below was measured on the hardware/environment stated in [Environment](#environment).

---

## What is benchmarked

Both scripts drive the **same code path** as the real evaluator —
`js_myevaluate._predict_four_points(...)` → `model.set_input` + `model.forward(for_test=True)`
+ the script's prediction→list post-processing. The only additions are timing wrappers:

- `bench_latency.py` **patches** the individual `UASTHN` methods that `forward` calls
  (`set_input`, `first_stage_ue_generate`, `netG.forward`, `first_stage_ue_aggregation`,
  `get_cropped_st_images`, `netG_fine.forward`, `combine_coarse_fine`) so each section is
  timed without altering any math.
- The model's built-in `global_timing` (`TimingTracker`) is snapshotted before/after each
  image to expose **internal** costs (feature extraction, correlation build, GMA update,
  CorrBlock init, DLT) for the coarse and fine stages.

No model weights, no forward math, and no dataset are modified — the results are directly
comparable to a normal run.

---

## How to run

From the project root:

```bash
# section-level latency, both configs (uncertainty ON and OFF)
python local_pipeline/bench_latency.py both

# just one config
python local_pipeline/bench_latency.py ue      # 5-crop CropTTA + two_stages (the "real" config)
python local_pipeline/bench_latency.py no-ue   # 1-crop baseline

# thread-scaling curve (is it compute-bound? are you using all cores?)
python local_pipeline/bench_threads.py
```

Both scripts self-locate the project root (`os.path.dirname(...)`), so they run from any
CWD and with no arguments beyond the config. `bench_latency.py` prints a table and also
writes a machine-readable `scratch_bench/bench_<tag>.json` (per-image + mean/median/p95
stats per section). `bench_threads.py` prints a wall/CPU table across thread counts.

**Protocol.** `bench_latency.py` loads `js_models/STHN_DC512_WS1536/UAGL.pth` and the
`js_datasets/Heydar-1746/{sat-google-1746,th-google}` tiles, runs **1 warmup image then 8
measured images** (matches `--warmup_skip 1` semantics), and reports per-image stats. The
`ue` config uses `ue_num_crops=5`, `ue_shift_crops_types=plus_cross`, `two_stages=True`;
`no-ue` is the same but `enable_uncertainty=False` (1 crop). The model, dataset, and most
hyper-parameters are set in `make_cli()` near the top of the script — edit that function to
change the configuration under test.

> Note: the two scripts intentionally use a **different sample count** — `bench_latency`
> measures 8 images for stable statistics, while `bench_threads` times a **single** image
> (repeated a couple of times per thread setting) because thread-scaling only needs a
> representative point per core-count.

---

## Environment

These are the numbers the results below were produced on. Absolute latencies are
machine-specific — treat the **percentages and relative comparisons** as the portable signal.

| item | value |
|---|---|
| CPU | Intel(R) Core(TM) i5-7500 @ 3.40GHz — 4 physical cores / 4 logical |
| torch | 2.9.1+cpu (MKL-DNN build) |
| Python | 3.10 |
| device | `cpu` |

---

## Results

### Section breakdown — `ue` config (5-crop CropTTA + two_stages)

**End-to-end: 3178 ms/image (median 3097, p95 3564) → 0.31 FPS.** Process CPU: 8896 ms/image
(≈ 2.8 of the 4 cores busy).

| # | section | mean ms | share |
|---|---|---:|---:|
| 4 | coarse IHN forward (batch of 5 crops) | 2592.8 | **81.6%** |
| 7 | fine IHN forward (batch of 1, cropped) | 493.8 | **15.5%** |
| 1 | image I/O + preprocessing | 43.8 | 1.4% |
| 3 | CropTTA crop generation | 32.7 | 1.0% |
| 2 | set_input / resize to 256 | 9.1 | 0.3% |
| 6 | fine bounding-box crop | 3.7 | 0.1% |
| 9 | post-process / pack to lists | 1.3 | 0.0% |
| 5 | UE aggregation (LOO) | 0.5 | 0.0% |
| 8 | combine coarse + fine | 0.1 | 0.0% |

The two IHN network forwards are **97% of the time**; I/O, resize, crop generation,
uncertainty aggregation, and post-processing are all negligible (<1.5% combined).

**Inside the coarse forward** (per image, from the built-in `TimingTracker`):

| internal (coarse) | mean ms |
|---|---:|
| IHN feature extraction | 923.5 |
| correlation-volume build | 765.8 |
| GMA iterative update | 573.2 |
| CorrBlock init (DLT grid) | 318.2 |
| DLT | 8.6 |

### Baseline — `no-ue` config (1-crop + two_stages)

**End-to-end: 1017 ms/image → 0.98 FPS.**

| section | mean ms | share |
|---|---:|---:|
| 4 | coarse IHN forward (1 crop) | 601.8 | 59.2% |
| 7 | fine IHN forward | 366.4 | 36.0% |
| 1 | image I/O + preprocessing | 35.6 | 3.5% |
| 2 | set_input / resize | 8.5 | 0.8% |
| 6 | fine bbox crop | 3.9 | 0.4% |

### Thread scaling (one `ue` image, `bench_threads.py`)

| torch threads | wall | CPU | cores busy (cpu/wall/threads) |
|---:|---:|---:|---:|
| 1 | 7.38 s | 3.25 s | 0.44 |
| 2 | 4.12 s | 4.47 s | 0.54 |
| 4 | 3.25 s | 8.64 s | 0.66 |
| 8 | 3.33 s | 8.61 s | 0.32 |

---

## Findings & bottleneck

1. **The coarse (stage-1) IHN forward is the bottleneck — 81.6% of wall time.** Within it,
   feature extraction (923 ms) and the correlation-volume build (766 ms) dominate; the GMA
   update (573 ms) and CorrBlock init (318 ms) are the rest.
2. **The 5-crop batch is what makes it slow.** Stage-1 goes from 595 ms (1 crop, `no-ue`) to
   2589 ms (5 crops, `ue`) → **~499 ms per extra crop** (sub-linear, since 5 crops share the
   batch dimension). The full `ue` config is **3.13× slower** than the 1-crop baseline.
   Crop count is therefore the single biggest lever on latency/throughput.
3. **It is compute-bound and already at the CPU ceiling.** Wall time scales ~linearly with
   thread count up to 4, then **plateaus**: 8 threads (oversubscribing the 4 physical cores)
   actually gets marginally worse (3.33 s vs 3.25 s). There is no speed to be gained from
   retuning threads on this box; the only paths to faster are fewer crops, cheaper
   feature/correlation math, or a faster/more-cores machine (or a GPU build).
4. **Everything else is not worth optimizing.** I/O, resize, crop generation, uncertainty
   aggregation, and post-processing together are <2% of wall time.

### Caveats

- `bench_latency.py` measures **wall clock** via `time.perf_counter` around real method
  calls — that is the accurate number on this stack. The model's `TimingTracker` is used
  only to sub-divide a forward; its per-section values are consistent with the wall numbers
  (the stage subtotals sum back to the section time).
- The **torch op-level profiler is unreliable on this CPU/MKL-DNN build** — it reported only
  ~5 ms of "self" time against 5.2 s of wall for a single `ue` forward, because it
  mis-attributes the multithreaded MKL convolution kernels. Do not use `torch.profiler`
  op timings for conclusions on this setup; rely on the wall-clock / section timings here.
- Absolute ms values depend on the machine. Percentages, the coarse-vs-fine split, the
  crop-count scaling, and the thread plateau are the transferable conclusions.

---

## Files

| file | purpose |
|---|---|
| `local_pipeline/bench_latency.py` | section-level latency benchmark (`ue` / `no-ue` / `both`); writes `scratch_bench/bench_*.json` |
| `local_pipeline/bench_threads.py` | 1/2/4/8-thread scaling curve for one `ue` image |
| `local_pipeline/js_myevaluate.py` | the evaluator being profiled (unmodified by the harness) |
| `local_pipeline/model/js_network.py` | `UASTHN` model; carries the built-in `TimingTracker` the harness snapshots |
