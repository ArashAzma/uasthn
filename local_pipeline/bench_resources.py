"""
Resource benchmark for the UASTHN inference path (memory / CPU / latency).

A background thread samples process RSS, container (cgroup) memory and CPU load
while the real inference code (js_myevaluate._predict_four_points) runs. At the end
it prints a summary and saves a PNG plot + CSV of the raw samples.

Place this file next to bench_latency.py (any folder that sits beside local_pipeline/),
then run from inside the container:

  python bench/bench_resources.py                # no uncertainty
  python bench/bench_resources.py --ue           # with CropTTA uncertainty (5 crops)
  python bench/bench_resources.py --repeats 10   # longer run, makes memory leaks visible

Run the two modes as separate processes so the peak of one doesn't hide the other.
"""
import argparse
import csv
import logging
import os
import sys
import threading
import time

import matplotlib

matplotlib.use("Agg")  # headless container: write a PNG instead of opening a window
import matplotlib.pyplot as plt
import numpy as np
import psutil

MB = 2 ** 20


# ----------------------------------------------------------------------------
# cgroup helpers (container-level numbers; psutil.virtual_memory() would show the HOST)
# ----------------------------------------------------------------------------
def _read_int(path):
    try:
        with open(path) as f:
            s = f.read().strip()
        return None if s == "max" else int(s)
    except (OSError, ValueError):
        return None


def cgroup_mem_current():
    v = _read_int("/sys/fs/cgroup/memory.current")  # cgroup v2
    if v is None:
        v = _read_int("/sys/fs/cgroup/memory/memory.usage_in_bytes")  # cgroup v1
    return v


def cgroup_mem_peak():
    v = _read_int("/sys/fs/cgroup/memory.peak")
    if v is None:
        v = _read_int("/sys/fs/cgroup/memory/memory.max_usage_in_bytes")
    return v


def cgroup_mem_limit():
    v = _read_int("/sys/fs/cgroup/memory.max")
    if v is None:
        v = _read_int("/sys/fs/cgroup/memory/memory.limit_in_bytes")
    if v is not None and v > (1 << 50):  # "unlimited" in cgroup v1
        return None
    return v


def available_cores():
    try:
        return len(os.sched_getaffinity(0))  # respects --cpuset-cpus
    except AttributeError:
        return os.cpu_count() or 1


# ----------------------------------------------------------------------------
# Sampler
# ----------------------------------------------------------------------------
class Sampler(threading.Thread):
    """Samples (t, process RSS MB, container memory MB, cores busy) every `interval` s."""

    def __init__(self, interval=0.05):
        super().__init__(daemon=True)
        self.interval = interval
        self.proc = psutil.Process()
        self.rows = []
        self.marks = []
        self._halt = threading.Event()  # NB: not "_stop", that name belongs to Thread
        self.t0 = time.perf_counter()

    def mark(self, label):
        self.marks.append((time.perf_counter() - self.t0, label))

    def run(self):
        self.proc.cpu_percent(None)  # first call only sets the baseline
        while not self._halt.is_set():
            t = time.perf_counter() - self.t0
            rss = self.proc.memory_info().rss / MB
            cg = cgroup_mem_current()
            cpu = self.proc.cpu_percent(None) / 100.0  # 1.0 == one core fully busy
            self.rows.append((t, rss, cg / MB if cg else np.nan, cpu))
            self._halt.wait(self.interval)

    def stop(self):
        self._halt.set()
        self.join()


# ----------------------------------------------------------------------------
# Plot
# ----------------------------------------------------------------------------
def plot_results(rows, marks, img_ends, lat, tag, out_png, limit_mb, n_cores, inf_start):
    t, rss, cg, cpu = rows[:, 0], rows[:, 1], rows[:, 2], rows[:, 3]
    fig, ax = plt.subplots(
        3, 1, figsize=(12, 10), gridspec_kw={"height_ratios": [3, 2, 2]}
    )

    # --- memory ---
    ax[0].plot(t, rss, label="process RSS", lw=1.8)
    if not np.all(np.isnan(cg)):
        ax[0].plot(t, cg, label="container memory (cgroup)", lw=1.2, alpha=0.8)
    if limit_mb:
        ax[0].axhline(limit_mb, color="red", ls="--", label=f"container limit {limit_mb / 1024:.1f} GB")
    ax[0].axhline(4096, color="gray", ls=":", label="4 GB (Pi total)")
    ax[0].set_ylabel("Memory (MB)")
    ax[0].set_title(f"UASTHN inference resource usage [{tag}]")
    ax[0].legend(loc="center right", fontsize=9)

    # --- CPU ---
    ax[1].plot(t, cpu, color="tab:green", lw=1.2)
    ax[1].axhline(n_cores, color="red", ls="--", label=f"{n_cores} cores available")
    ax[1].set_ylabel("Cores busy")
    ax[1].set_ylim(0, n_cores * 1.15)
    ax[1].legend(loc="upper left", fontsize=9)

    # phase markers + warm-up shading on the two time-series panels
    for a in ax[:2]:
        for tm, label in marks:
            a.axvline(tm, color="black", alpha=0.25, lw=0.8)
        if img_ends:
            a.axvspan(inf_start, img_ends[0], color="orange", alpha=0.15)
    for tm, label in marks:
        ax[0].text(tm, ax[0].get_ylim()[1], " " + label, rotation=90, va="top", ha="right", fontsize=8)
    ax[1].set_xlabel("Time (s)   [orange = first image / warm-up]")

    # --- latency per image ---
    idx = np.arange(1, len(lat) + 1)
    colors = ["tab:orange"] + ["tab:blue"] * (len(lat) - 1)
    ax[2].bar(idx, np.array(lat) * 1000, color=colors)
    if len(lat) > 1:
        med = np.median(np.array(lat[1:]) * 1000)
        ax[2].axhline(med, color="black", ls="--", label=f"median (excl. warm-up) {med:.0f} ms")
        ax[2].legend(loc="upper right", fontsize=9)
    ax[2].set_xlabel("Image #")
    ax[2].set_ylabel("Latency (ms)")

    fig.tight_layout()
    fig.savefig(out_png, dpi=130)
    plt.close(fig)


# ----------------------------------------------------------------------------
# Pipeline config (same settings as bench_latency.py)
# ----------------------------------------------------------------------------
def make_cli(enable_uncertainty):
    return argparse.Namespace(
        eval_model="js_models/STHN_DC512_WS1536/UAGL.pth",
        eval_model_fine=None,
        satellite_dir="js_datasets/Heydar-1746/sat-google-1746",
        thermal_dir="js_datasets/Heydar-1746/th-google",
        num_samples=1782, tiles_per_satellite=9,  # only used to find which pairs exist
        custom="satcrop", database_size=1536, database_size_large=1746,
        resize_width=256, iters_lev0=6, iters_lev1=6, corr_level=4, fine_padding=32,
        two_stages=True, device="cpu", force_fp32=False, jetson_mode=False, cpu_threads=0,
        disable_tqdm=True, warmup_skip=1, log_dir="scratch_bench_logs",
        enable_uncertainty=enable_uncertainty,
        ue_num_crops=5, ue_shift=210, ue_shift_crops_types="plus_cross",
        ue_std_method="all", ue_agg="zero", ue_combine="max", ue_seed=0,
        ue_rej_std=[0.5, 1.0, 2.0], check_step=-1, ensemble_models_file=None,
        ue1_loo=enable_uncertainty, ue1_loo_n=1, ue2_loo=False, ue2_loo_n=1,
        ue_sec="none", ue_sec_trigger_range=[4.0, 10.0],
        ue_sec_crops_n=4, ue_sec_points_n=4, ue_sec_points_width=48,
        ue_sec_crops_mode="random", ue_sec_points_mode="rand",
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ue", action="store_true", help="enable CropTTA uncertainty estimation")
    ap.add_argument("--repeats", type=int, default=5, help="passes over the image pairs that exist on disk")
    ap.add_argument("--interval", type=float, default=0.05, help="sampling interval in seconds")
    ap.add_argument("--out_dir", default="bench_out")
    a = ap.parse_args()
    tag = "ue" if a.ue else "no_ue"

    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # project root
    sys.path[:0] = [os.path.join(here, "local_pipeline"), here]
    os.chdir(here)
    os.makedirs(a.out_dir, exist_ok=True)

    # Start sampling BEFORE the heavy imports so their memory cost shows up too.
    sampler = Sampler(a.interval)
    sampler.start()
    sampler.mark("start")

    import torch
    import torchvision.transforms as transforms
    import torchvision.transforms.functional as TF
    from PIL import Image

    import js_myevaluate as jm
    from model.js_network import UASTHN

    sampler.mark("imports done")

    cli = make_cli(a.ue)
    args = jm._build_runtime_args(cli)
    model = UASTHN(args)
    sampler.mark("model created")
    jm._load_model_weights(model, args, logging.getLogger("UASTHN"))
    sampler.mark("weights loaded")

    # Only use image pairs that actually exist on disk.
    sat_dir = jm._resolve_path(cli.satellite_dir)
    th_dir = jm._resolve_path(cli.thermal_dir)
    pairs = []
    for i in range(cli.num_samples):
        s = i // cli.tiles_per_satellite + 1
        th = i % cli.tiles_per_satellite + 1
        p1 = os.path.join(sat_dir, f"{s}.tif")
        p2 = os.path.join(th_dir, f"{s}_{th}.tif")
        if os.path.exists(p1) and os.path.exists(p2):
            pairs.append((p1, p2))
    if not pairs:
        sampler.stop()
        sys.exit("No image pairs found on disk.")
    print(f"{len(pairs)} image pairs x {a.repeats} repeats = {len(pairs) * a.repeats} inferences [{tag}]")

    thermal_tf = transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((args.resize_width, args.resize_width)),
        transforms.ToTensor(),
    ])

    lat, img_ends = [], []
    sampler.mark("inference start")
    inf_start = sampler.marks[-1][0]
    with torch.inference_mode():
        for _ in range(a.repeats):
            for p1, p2 in pairs:
                t0 = time.perf_counter()
                img1 = TF.to_tensor(Image.open(p1).convert("RGB")).unsqueeze(0)
                img2 = thermal_tf(Image.open(p2)).unsqueeze(0)
                jm._predict_four_points(model, img1, img2, args)
                lat.append(time.perf_counter() - t0)
                img_ends.append(time.perf_counter() - sampler.t0)
    sampler.mark("done")
    sampler.stop()

    rows = np.array(sampler.rows)
    limit = cgroup_mem_limit()
    limit_mb = limit / MB if limit else None
    n_cores = available_cores()

    # raw samples
    csv_path = os.path.join(a.out_dir, f"samples_{tag}.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_s", "rss_mb", "container_mb", "cores_busy"])
        w.writerows(rows.tolist())

    # summary
    inf = rows[rows[:, 0] >= inf_start]
    peak_cg = cgroup_mem_peak()
    peak_cg_mb = peak_cg / MB if peak_cg else float(np.nanmax(rows[:, 2]))
    lat_ms = np.array(lat[1:] if len(lat) > 1 else lat) * 1000
    print("\n" + "=" * 62)
    print(f"RESOURCE SUMMARY [{tag}]  ({len(lat)} inferences, first = warm-up)")
    print("=" * 62)
    print(f"Peak process RSS         : {rows[:, 1].max():8.0f} MB")
    print(f"Peak container memory    : {peak_cg_mb:8.0f} MB" + (f"  (limit {limit_mb:.0f} MB)" if limit_mb else ""))
    print(f"Headroom vs 4 GB total   : {4096 - peak_cg_mb:8.0f} MB  (Pi OS itself needs ~300-600 MB)")
    print(f"RSS before inference     : {rows[rows[:, 0] < inf_start][-1, 1]:8.0f} MB  (python + torch + model)")
    print(f"Avg cores busy (infer.)  : {inf[:, 3].mean():8.2f} of {n_cores}")
    print(f"Peak cores busy          : {inf[:, 3].max():8.2f}")
    print(f"Latency median / p95     : {np.median(lat_ms):8.0f} / {np.percentile(lat_ms, 95):.0f} ms   (this machine, not a Pi)")
    if len(lat) > 2:
        after_first = rows[rows[:, 0] >= img_ends[0]][0, 1]
        print(f"RSS growth after warm-up : {rows[-1, 1] - after_first:+8.0f} MB  (close to 0 = no leak)")

    png_path = os.path.join(a.out_dir, f"resources_{tag}.png")
    plot_results(rows, sampler.marks, img_ends, lat, tag, png_path, limit_mb, n_cores, inf_start)
    print(f"\nPlot : {os.path.abspath(png_path)}")
    print(f"CSV  : {os.path.abspath(csv_path)}")


if __name__ == "__main__":
    main()
