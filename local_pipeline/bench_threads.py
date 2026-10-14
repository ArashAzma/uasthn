"""Thread-scaling: time one UE image at N intra-op threads (1,2,4,8)."""
import sys, os, time
import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # project root
LP = os.path.join(HERE, "local_pipeline")
sys.path.insert(0, LP)
sys.path.insert(0, HERE)
os.chdir(HERE)

import argparse
import js_myevaluate as jm
from model.js_network import UASTHN

def make_cli():
    return argparse.Namespace(
        eval_model="js_models/STHN_DC512_WS1536/UAGL.pth",
        eval_model_fine=None,
        satellite_dir="js_datasets/Heydar-1746/sat-google-1746",
        thermal_dir="js_datasets/Heydar-1746/th-google",
        num_samples=9, tiles_per_satellite=9,
        custom="satcrop", database_size=1536, database_size_large=1746,
        resize_width=256, iters_lev0=6, iters_lev1=6, corr_level=4, fine_padding=32,
        two_stages=True, device="cpu", force_fp32=False, jetson_mode=False, cpu_threads=0,
        disable_tqdm=True, warmup_skip=1, log_dir=r"C:\Users\a.azma\AppData\Local\hermes\cache\scratch\bench_logs",
        enable_uncertainty=True, ue_num_crops=5, ue_shift=210, ue_shift_crops_types="plus_cross",
        ue_std_method="all", ue_agg="zero", ue_combine="max", ue_seed=0,
        ue_rej_std=[0.5, 1.0, 2.0], check_step=-1, ensemble_models_file=None,
        ue1_loo=True, ue1_loo_n=1, ue2_loo=False, ue2_loo_n=1,
        ue_sec="none", ue_sec_trigger_range=[4.0, 10.0],
        ue_sec_crops_n=4, ue_sec_points_n=4, ue_sec_points_width=48,
        ue_sec_crops_mode="random", ue_sec_points_mode="rand",
    )

args = jm._build_runtime_args(make_cli())
model = UASTHN(args)
jm._load_model_weights(model, args, __import__("logging").getLogger("UASTHN"))

import torchvision.transforms.functional as TF
from PIL import Image
import torchvision.transforms as transforms
tt = transforms.Compose([transforms.Grayscale(num_output_channels=3), transforms.Resize((256, 256)), transforms.ToTensor()])
sat = os.path.join(HERE, "js_datasets/Heydar-1746/sat-google-1746/1.tif")
th = os.path.join(HERE, "js_datasets/Heydar-1746/th-google/1_1.tif")
img1 = TF.to_tensor(Image.open(sat).convert("RGB")).unsqueeze(0)
img2 = tt(Image.open(th)).unsqueeze(0)

print(f"{'threads':>7} | {'wall s':>8} | {'CPU s':>8} | cores-busy")
results = []
for n in (1, 2, 4, 8):
    torch.set_num_threads(n)
    with torch.inference_mode():
        jm._predict_four_points(model, img1, img2, args)  # warm at this config
    ts = []
    for _ in range(2):
        t0 = time.perf_counter(); c0 = time.process_time()
        with torch.inference_mode():
            jm._predict_four_points(model, img1, img2, args)
        ts.append((time.perf_counter() - t0, time.process_time() - c0))
    w = min(t[0] for t in ts); c = min(t[1] for t in ts)
    print(f"{n:>7} | {w:8.2f} | {c:8.2f} | {c/w/n:.2f}")
    results.append((n, w, c))
print("\ndone")
