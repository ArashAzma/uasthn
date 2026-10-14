"""
Section-level latency benchmark for js_myevaluate.py inference path.

Runs the EXACT same code path the user's command uses (js_myevaluate._predict_four_points,
which calls model.set_input + model.forward(for_test=True)), but times each section
by patching the individual methods UASTHN.forward calls, and mirrors the script's
post-processing (prediction -> list) code.

Protocol: 1 warmup image, then 8 measured images (matches --warmup_skip 1 semantics).
"""
import sys, os, time, json, argparse
from collections import defaultdict
import statistics

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # project root
LP = os.path.join(HERE, "local_pipeline")
sys.path.insert(0, LP)
sys.path.insert(0, HERE)
os.chdir(HERE)

import numpy as np
import torch
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF
from PIL import Image

import js_myevaluate as jm
from model.js_network import UASTHN

SCRATCH = os.path.join(HERE, "scratch_bench")  # benchmark JSON outdir (created if missing)


def make_cli(enable_uncertainty: bool):
    return argparse.Namespace(
        eval_model="js_models/STHN_DC512_WS1536/UAGL.pth",
        eval_model_fine=None,
        satellite_dir="js_datasets/Heydar-1746/sat-google-1746",
        thermal_dir="js_datasets/Heydar-1746/th-google",
        num_samples=9,
        tiles_per_satellite=9,
        custom="satcrop",
        database_size=1536,
        database_size_large=1746,
        resize_width=256,
        iters_lev0=6,
        iters_lev1=6,
        corr_level=4,
        fine_padding=32,
        two_stages=True,
        device="cpu",
        force_fp32=False,
        jetson_mode=False,
        cpu_threads=0,
        disable_tqdm=True,
        warmup_skip=1,
        log_dir=os.path.join(HERE, "scratch_bench_logs"),
        # UE settings
        enable_uncertainty=enable_uncertainty,
        ue_num_crops=5,
        ue_shift=210,
        ue_shift_crops_types="plus_cross",
        ue_std_method="all",
        ue_agg="zero",
        ue_combine="max",
        ue_seed=0,
        ue_rej_std=[0.5, 1.0, 2.0],
        check_step=-1,
        ensemble_models_file=None,
        ue1_loo=enable_uncertainty,
        ue1_loo_n=1,
        ue2_loo=False,
        ue2_loo_n=1,
        ue_sec="none",
        ue_sec_trigger_range=[4.0, 10.0],
        ue_sec_crops_n=4,
        ue_sec_points_n=4,
        ue_sec_points_width=48,
        ue_sec_crops_mode="random",
        ue_sec_points_mode="rand",
    )


class SectionTimer:
    """Accumulates elapsed time into a per-image dict (reset each image)."""
    def __init__(self):
        self.cur = {}

    def reset(self):
        self.cur = {}

    def add(self, name, t0):
        self.cur[name] = self.cur.get(name, 0.0) + (time.perf_counter() - t0)

    def snapshot(self):
        return dict(self.cur)


def patch_model(model, st: SectionTimer):
    """Patch the methods UASTHN.forward calls so each section is timed."""
    def make_timed(name, orig):
        def w(*args, **kwargs):
            t0 = time.perf_counter()
            try:
                return orig(*args, **kwargs)
            finally:
                st.add(name, t0)
        return w

    model.set_input = make_timed("2_set_input_resize256", model.set_input)
    if hasattr(model, "first_stage_ue_generate"):
        model.first_stage_ue_generate = make_timed("3_croptta_crop_gen", model.first_stage_ue_generate)
    model.netG.forward = make_timed("4_coarse_ihn_forward", model.netG.forward)
    model.first_stage_ue_aggregation = make_timed("5_ue1_aggregation", model.first_stage_ue_aggregation)
    model.get_cropped_st_images = make_timed("6_fine_bbox_crop", model.get_cropped_st_images)
    if hasattr(model, "netG_fine"):
        model.netG_fine.forward = make_timed("7_fine_ihn_forward", model.netG_fine.forward)
    model.combine_coarse_fine = make_timed("8_coarse_fine_combine", model.combine_coarse_fine)


def snap_tracker(tracker):
    return {k: (len(v), float(sum(v))) for k, v in tracker.accumulated.items()}


def postprocess(model, four_pred, uncertainty, args, four_point_resized_satellite, scale, st, i):
    """Replicates js_myevaluate loop post-processing lines (prediction -> python lists)."""
    t0 = time.perf_counter()
    four_point_1 = four_pred + four_point_resized_satellite
    four_point_1 = four_point_1.flatten(2).permute(0, 2, 1).contiguous()
    four_point_1 = four_point_1 * scale
    points = four_point_1.squeeze(0).cpu().tolist()
    flat_points = [coord for point in points for coord in point]

    if uncertainty is not None:
        unc_value = uncertainty.view(-1).mean().cpu().item()
    else:
        unc_value = np.nan

    iter_vals = []
    for iter_i in range(0, args.iters_lev0):
        four_point_iter = model.four_preds_list[iter_i][0] + four_point_resized_satellite
        four_point_iter = four_point_iter.flatten(2).permute(0, 2, 1).contiguous()
        four_point_iter = four_point_iter * scale
        iter_points = four_point_iter.squeeze(0).cpu().tolist()
        iter_vals.extend([coord for point in iter_points for coord in point])

    crop_vals = []
    for crop_i in range(1, args.ue_num_crops):
        four_point_crop = model.four_preds_list[-1][crop_i] + four_point_resized_satellite
        four_point_crop = four_point_crop.flatten(2).permute(0, 2, 1).contiguous()
        four_point_crop = four_point_crop * scale
        crop_points = four_point_crop.squeeze(0).cpu().tolist()
        crop_vals.extend([coord for point in crop_points for coord in point])

    for crop_i in range(1, args.ue_num_crops):
        for iter_i in range(args.iters_lev0):
            four_point_crop = model.four_preds_list[iter_i][crop_i] + four_point_resized_satellite
            four_point_crop = four_point_crop.flatten(2).permute(0, 2, 1).contiguous()
            four_point_crop = four_point_crop * scale
            crop_points = four_point_crop.squeeze(0).cpu().tolist()
            crop_vals.extend([coord for point in crop_points for coord in point])

    row = [i, flat_points] + [unc_value] + iter_vals + crop_vals
    st.add("9_postprocess_pack", t0)
    return row


def run_benchmark(enable_uncertainty: bool):
    cli = make_cli(enable_uncertainty)
    args = jm._build_runtime_args(cli)

    tag = "ue" if enable_uncertainty else "no-ue"
    os.makedirs(SCRATCH, exist_ok=True)
    out_json = os.path.join(SCRATCH, f"bench_{tag}.json")

    model = UASTHN(args)
    jm._load_model_weights(model, args, __import__("logging").getLogger("UASTHN"))

    # real timer instance
    st = SectionTimer()
    patch_model(model, st)

    thermal_transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((args.resize_width, args.resize_width)),
        transforms.ToTensor(),
    ])
    four_point_resized_satellite = jm._create_reference_points(args)
    scale = args.database_size / args.resize_width

    satellite_dir = jm._resolve_path(cli.satellite_dir)
    thermal_dir = jm._resolve_path(cli.thermal_dir)

    tracker = model.global_timing

    warmup = 1
    per_image = []
    wall_total = 0.0

    with torch.inference_mode():
        for i in range(cli.num_samples):
            sat_idx = i // cli.tiles_per_satellite + 1
            th_idx = i % cli.tiles_per_satellite + 1
            p1 = os.path.join(satellite_dir, f"{sat_idx}.tif")
            p2 = os.path.join(thermal_dir, f"{sat_idx}_{th_idx}.tif")

            wall0 = time.perf_counter()
            cpu0 = time.process_time()
            tb = snap_tracker(tracker)
            st.reset()

            # 1) image I/O + preprocessing (same code as js_myevaluate)
            t0 = time.perf_counter()
            img1 = TF.to_tensor(Image.open(p1).convert("RGB")).unsqueeze(0)
            img2 = thermal_transform(Image.open(p2)).unsqueeze(0)
            st.add("1_image_io_preprocess", t0)

            # 2-8) full forward (same call as js_myevaluate)
            t0 = time.perf_counter()
            four_pred, uncertainty, ue_mask = jm._predict_four_points(model, img1, img2, args)
            st.add("2plus_fwd_total", t0)

            # 9) post-processing
            row = postprocess(model, four_pred, uncertainty, args, four_point_resized_satellite, scale, st, i)

            wall = time.perf_counter() - wall0
            cpu = time.process_time() - cpu0
            ta = snap_tracker(tracker)
            internal = {
                k: {
                    "total_s": ta[k][1] - tb.get(k, (0, 0.0))[1],
                    "calls": ta[k][0] - tb.get(k, (0, 0))[0],
                }
                for k in ta
            }
            if i >= warmup:
                per_image.append({
                    "image": i + 1,
                    "wall_s": wall,
                    "cpu_s": cpu,
                    "sections": st.snapshot(),
                    "internal": internal,
                })
            else:
                print(f"[warmup] img{i+1}: wall={wall:.3f}s")

    # ---- aggregate ----
    n = len(per_image)
    sections = sorted({s for rec in per_image for s in rec["sections"].keys()})
    internal_keys = sorted({k for rec in per_image for k in rec["internal"].keys()})

    def stats(vals):
        vals = np.array(vals)
        return {
            "mean_s": float(vals.mean()),
            "median_s": float(np.median(vals)),
            "p95_s": float(np.percentile(vals, 95)),
            "min_s": float(vals.min()),
            "max_s": float(vals.max()),
            "total_s": float(vals.sum()),
        }

    section_stats = {}
    for s in sections:
        vals = [rec["sections"].get(s, 0.0) for rec in per_image]
        section_stats[s] = stats(vals)

    internal_stats = {}
    for k in internal_keys:
        totals = [rec["internal"].get(k, {"total_s": 0.0})["total_s"] for rec in per_image]
        s_ = stats(totals)
        s_["calls_per_img_mean"] = float(np.mean([rec["internal"].get(k, {"calls": 0})["calls"] for rec in per_image]))
        internal_stats[k] = s_

    wall = stats([r["wall_s"] for r in per_image])
    cpu = stats([r["cpu_s"] for r in per_image])

    total_mean = wall["mean_s"]
    result = {
        "tag": tag,
        "n_measured": n,
        "wall_per_image": wall,
        "cpu_per_image": cpu,
        "sections": section_stats,
        "internal": internal_stats,
    }
    for name, s in section_stats.items():
        s["share_pct"] = 100.0 * s["mean_s"] / total_mean if total_mean else 0.0
    for name, s in internal_stats.items():
        s["share_pct"] = 100.0 * s["mean_s"] / total_mean if total_mean else 0.0

    with open(out_json, "w") as f:
        json.dump(result, f, indent=1)

    # ---- print table ----
    print(f"\n{'='*96}\nBENCHMARK [{tag}]  measured images: {n}  (1 warmup excluded)\n{'='*96}")
    print(f"End-to-end wall per image: mean {wall['mean_s']*1000:8.1f} ms | median {wall['median_s']*1000:8.1f} ms | p95 {wall['p95_s']*1000:8.1f} ms | min {wall['min_s']*1000:8.1f} | max {wall['max_s']*1000:8.1f}")
    print(f"Process CPU per image:     mean {cpu['mean_s']*1000:8.1f} ms  (CPU-bound fraction {100*cpu['mean_s']/wall['mean_s']:.0f}% of wall)")
    print(f"FPS: {1.0/wall['mean_s']:.2f}\n")
    print(f"{'SECTION':<34} | {'mean ms':>9} | {'p95 ms':>9} | {'total s':>8} | {'share':>6}")
    print("-"*96)
    order = ["1_image_io_preprocess", "2_set_input_resize256", "3_croptta_crop_gen",
             "4_coarse_ihn_forward", "5_ue1_aggregation", "6_fine_bbox_crop",
             "7_fine_ihn_forward", "8_coarse_fine_combine", "2plus_fwd_total",
             "9_postprocess_pack"]
    shown = []
    for s in order:
        if s in section_stats:
            x = section_stats[s]
            marker = "  (2+3+4+5+6+7+8)" if s == "2plus_fwd_total" else ""
            print(f"{s:<34} | {x['mean_s']*1000:9.1f} | {x['p95_s']*1000:9.1f} | {x['total_s']:8.2f} | {x['share_pct']:5.1f}%{marker}")
            shown.append(s)
    for s in sections:
        if s not in shown:
            x = section_stats[s]
            print(f"{s:<34} | {x['mean_s']*1000:9.1f} | {x['p95_s']*1000:9.1f} | {x['total_s']:8.2f} | {x['share_pct']:5.1f}%")
    print("-"*96)
    print(f"\n--- Inside IHN forward (from built-in TimingTracker) ---")
    print(f"{'INTERNAL (per IHN call set)':<34} | {'mean ms':>9} | {'calls/img':>9} | {'total s':>8} | {'share':>6}")
    for k in internal_stats:
        x = internal_stats[k]
        print(f"{k:<34} | {x['mean_s']*1000:9.1f} | {x['calls_per_img_mean']:9.2f} | {x['total_s']:8.2f} | {x['share_pct']:5.1f}%")
    print(f"\nJSON: {out_json}\n")
    return result


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "both"
    if which in ("ue", "both"):
        run_benchmark(True)
    if which in ("no-ue", "both"):
        run_benchmark(False)
