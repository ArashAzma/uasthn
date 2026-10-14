# UASTHN Pipeline — How It Works

A from-zero explanation of the `local_pipeline/js_myevaluate.py` inference pipeline,
grounded in the actual code. Read top to bottom; each section is self-contained.
For measured latency of each section, see [BENCHMARKING.md](BENCHMARKING.md).
For a visual of the whole flow, open [PIPELINE_DIAGRAM.html](PIPELINE_DIAGRAM.html) in a browser.

---

## 1. The problem in one sentence

You have **two images of the same ground area** from different sensors — a **satellite
(optical)** image and a **thermal (infrared)** image — at different sizes and in different
"languages" (color vs. heat). The job is to find the **geometric transform** (where every
point moves) that aligns the thermal onto the satellite, so the two can be stacked into one
fused map. This is image *registration*.

The name: **UASTHN** = **U**ncertainty-**A**ware **S**atellite-**T**hermal **H**omography
**N**etwork. The "uncertainty-aware" part is the signature feature (§5).

---

## 2. What the code actually is

It's built on **PyTorch**. One model file (~12 MB, `UAGL.pth`) loads, but it is **not one
big neural network** — it is **two small networks** inside a **quasi-classical
algorithm**:

- `netG` — the *coarse* IHN (Iterative Homography Network)
- `netG_fine` — the *fine* IHN

Each IHN is itself small (a CNN encoder + a GMA update block). Everything else —
building the correlation volume, the 6-iteration corner-refinement loop, CropTTA,
uncertainty aggregation, the fine-crop, the coarse/fine combine — is **explicit math**,
not learned inference. That means a meaningful share of the runtime is "classical"
computation (convolutions aside), which is why even small CPU-level changes matter a lot
(§8).

---

## 3. The core trick: 4 corners, not a million pixels

The classic way to align two images is a **dense flow field** — for *every* pixel, a
"(dx, dy) to move." For a 256×256 image that is ~65,000 values.

This model instead predicts the displacement of just **4 corners** of a square:

```
  tl ──────────── tr
   │                │
   │                │
  bl ──────────── br
```

4 corner displacements = 8 numbers, which is exactly the degrees of freedom of a
**homography** (a 4-corner warp). So those 4 numbers define a full 2D warp (shift +
rotation + scale + shear) that aligns the whole image between the corners.

**Why 4 corners?** Two points would only say *how far* the thermal is shifted. Four
corners additionally encode *rotation / scale / skew* — the top-right may move differently
from the top-left. It is the smallest representation that describes a complete 2D
registration.

### How the 4 corners get refined (inside one stage — the "IHN")

1. **Encoder CNN** — run both images through a convolutional net to get a *feature map*
   each (256×256 → 64×64). Matching on semantic features (shape/texture), not raw pixel
   color, is what lets a color photo and a thermal image match at all.
2. **Correlation volume** — for every point, build a "how well does my neighborhood match
   over there?" lookup across candidate offsets (the classic PWC-Net-style correlation
   volume).
3. **GMA update block** — a small net reads the correlation evidence and outputs a *delta*
   nudge for each of the 4 corners.
4. **Iterate** — apply the delta, rebuild the warp, repeat. **6 iterations per stage**
   (`--iters_lev0` / `--iters_lev1`, default 6).

This is effectively neural-net gradient descent: start from a guess (no motion), look at
the evidence, take a small correction, repeat until the corners settle. That whole block
is **Stage 1 (coarse)**.

---

## 4. The two stages: coarse, then zoom-and-refine

Coarse over the full frame is fast but low-resolution (one feature pixel ≈ several real
pixels), so the corners land *near* the answer, not *on* it. So:

1. **Stage 1 (coarse)** — full 256×256, 6 iterations → a rough 4-corner answer.
2. **Crop** — take that rough answer, scale it back to original pixel space, draw a tight
   **bounding box** around the 4 corners (plus `fine_padding`), and crop the satellite
   into that box (`get_cropped_st_images`).
3. **Stage 2 (fine)** — run the same IHN again, but on that tight box. The same 256×256
   canvas now covers a much smaller area → effectively **zoomed in**, so the corners
   become precise. 6 more iterations. (`--two_stages`)
4. **Combine** — fold the fine corners back through the bbox into global coordinates
   (`combine_coarse_fine`: `D_refined = D_fine * kappa + D_bbox / alpha`).

Standard coarse→then→fine: cheap global search first, then spend resolution budget only
where you already know the answer roughly is.

> **Why crop the *main* crop tightly, not from inside an offset crop?** If you crop from
> inside an offset sub-window, you shrink the search domain and lose the variance the
> offset crops were providing. So the uncertainty lives at the **coarse** level (where the
> 5 windows genuinely disagree about position) and the fine stage just refines the
> center crop's already-committed answer.

---

## 5. The signature feature: CropTTA → data uncertainty

This is `--enable_uncertainty --ue_num_crops 5`.

**The motivating question:** we don't actually know whether the thermal's field of view
is even inside our satellite frame, *or which part of the frame it falls in* — the center
crop, or one of the others? So we try several candidate positions and see where they
agree.

1. **Crop the *satellite* 5 ways** — one **center** 1536-window (the "main crop") plus 4
   shifted windows. The shift is derived from the frame: `ue_shift = 1746 − 1536 = 210`
   px of margin; `plus_cross` lays the 4 offset windows up/left/down/right (a plus), then
   switches to a corner (cross) pattern. Each becomes a 256×256 image.
2. **Match each against the thermal** — all 5 go through Stage 1 **as one batch**
   (this is why Stage 1 costs ~5× a single image).
3. **Uncertainty = spread of the 5 answers.** Intuition: if the match is *genuine*, all
   5 crops should land their 4 corners in (nearly) the same place → small variance. If
   the scene is ambiguous (repeated texture, blur, few features), they scatter → large
   variance.
4. **Outlier filter before the variance (LOO).** `loo_keep_indices(preds, n_remove=1)`:
   iteratively drop the prediction farthest from the leave-one-out mean, then compute the
   std on the survivors. This stops one bad crop from dragging the variance.
   (`--ue1_loo --ue1_loo_n 1`)
5. **Reject if uncertain.** In the driver, if the mean uncertainty exceeds the threshold
   (`--ue_rej_std`, default `[0.5, 1.0, 2.0]` — a tile is rejected when it is *not*
   ≤ 2.0) the row is flagged rejected. In a real run, 3 of 9 tiles were rejected this way.

This measures **data uncertainty** (how ambiguous *the image itself* is), not model
error.

> ⚠️ **The final answer is the CENTER crop's prediction, not a mean of 5.** The 4 offset
> crops contribute **only** to the uncertainty score. In `ue_aggregation`, the
> std is computed over all 5, but the `four_pred` that carries forward (to Stage 2 and to
> the Excel `x1..y4`) is crop 0's. The center crop is designated "main" simply so there is
> a canonical coordinate to report — it isn't that the center is special.

---

## 6. Paper vs. this codebase

The **original paper** crops the **thermal** image (its "main crop" = the full,
uncropped thermal). **This codebase flips it**: crops are on the **satellite** frame
(main crop = the center 1536 window of the 1746 frame). You can see both paths in the
code — `first_stage_ue_generate_bbox` calls `crop_and_resize(image_1_ori, ...)` for the
`satcrop` (satellite) case and `crop_and_resize(self.image_2, ...)` for the
non-`satcrop` (thermal) case. The whole `ue_*` machinery (CropTTA, LOO, thresholds) is
the contribution layered on top of the original matching code.

> The doctor has said the original-paper algorithm (right-side diagram) is *not* the
> target — work stays on this satellite-crop version.

---

## 7. The full flow, end to end

```
  satellite .tif            thermal .tif
  1746×1746                1536×1536
       └────────────┬──────────────┘
                    ▼
   PREPROCESS    sat 1746→256×256 (base) · thermal→grayscale→256×256
                    ▼
   CROPTTA       sat 1746 → 5 sliding 1536 windows → 5×256 (satellite-side)
                thermal stays 1 (replicated ×5)  →  batch of 5
                    ▼
   ┌─── STAGE 1 · COARSE  (batch of 5, IHN) ───┐
   │  Encoder CNN → CorrVolume → GMA ×6 iters  │  ← ~81.6% of runtime here
   │  → 4-corner homography per crop          │
   └──────────────────────┬─────────────────────┘
                          ▼
   UNCERTAINTY   LOO filter (drop far outlier) → std over remaining crops
                final 4 corners = CENTER crop's answer (NOT a mean)
                spread > threshold ⇒ tile flagged REJECTED
                          ▼
   FINE CROP     tight bbox around the 4 coarse corners (+padding) → crop satellite
                          ▼
   ┌─── STAGE 2 · FINE  (batch of 1, IHN on the crop) ───┐
   │  Encoder → Corr → GMA ×6  (zoomed in, finer)        │  ← ~15.5%
   │  → refined 4 corners in crop space                 │
   └──────────────────────┬──────────────────────────────┘
                          ▼
   COMBINE     map fine corners back through the bbox → global 4 corners
                          ▼
   OUTPUT      Excel row: x1..y4 (original pixels) + uncertainty + accept/reject
```

In code, per tile pair: load both `.tif`s → `model.set_input(sat, thermal)` →
`model.forward()` (runs all of the above) → read `model.four_pred` (the 4 corners, from
the center crop) and `model.std_four_pred_five_crops` (uncertainty) → append a row to
Excel. `--num_samples 9` → 9 rows.

---

## 8. Where the time and memory go (from the benchmark)

- **Stage 1 (coarse, batch of 5) = 81.6%** of wall time — it is literally 5 images in one
  forward pass, ≈ 499 ms per extra crop. **The one big lever is `--ue_num_crops`.**
- **Stage 2 (fine) = 15.5%** (a single-crop forward).
- **Everything else < 2%** combined (I/O, resize, crop generation, aggregation, Excel).
  Crop generation itself is cheap (~1% / 33 ms).
- **CPU, threading:** the code has no explicit threading; PyTorch's MKL backend auto-uses
  4 threads. The machine plateaus at 4 threads (8 is slightly worse) — it is at its CPU
  ceiling, so you can't gain by threading; you gain by *less work* (fewer crops) or a
  GPU.
- **Memory (the Raspberry/Jetson concern):** the 5-crop batch holds 5× the feature maps
  and correlation volume → it is the memory hog. On Jetson (8 GB shared) the script
  already clears the OS cache at the start (`os.system('sudo sync && echo 3 | sudo tee
  /proc/sys/vm/drop_caches')`), which is what let it run there. **If it still OOMs, run
  the no-uncertainty version: `--ue_num_crops 1`** (a single main crop, just matching) —
  that path uses far less memory.

---

## 9. Your exact command, mapped

| Flag | What it controls |
|---|---|
| `--custom satcrop` | satellite is a *large* 1746 frame; 1536 windows are slid to make crops (vs. plain tiles) |
| `--two_stages` | enable the coarse→fine cascade (Stage 2) |
| `--enable_uncertainty` | enable CropTTA + the std score + the reject flag |
| `--ue_num_crops 5` | the 5 sliding windows ("number of crops") |
| `--ue_shift 210` | crop offset from center; in `satcrop` mode this is derived as `1746 − 1536 = 210` |
| `--ue_shift_crops_types plus_cross` | layout of the 4 offset crops: plus (up/left/down/right) then cross (corners) |
| `--ue1_loo --ue1_loo_n 1` | leave-one-out filter: drop the single farthest crop before computing the std |
| `--ue_sec none` | secondary/tertiary re-run pass — **off** (would re-run coarse at offset positions when a middle uncertainty band is hit) |
| `--ue_rej_std 0.5 1.0 2.0` | reject thresholds (default); tile rejected if it is *not* ≤ 2.0 |
| `--num_samples 9 --tiles_per_satellite 9` | 9 pairs: satellite `#1` × thermal `1_1…1_9` |
| `--device cpu` | run on CPU (4-core i5-7500) |

---

## 10. Known rough edges (room to improve, without changing the model or I/O format)

- `for i in range(ue_num_crops - 1): # TODO for loop slow in inference, replace it` —
  the crop-offset loop is a Python for-loop; batch it.
- Redundant `.view(B//n, n, …)` reshapes and repeated `fnet`/`CorrBlock` setup in hot paths.
- `logging.debug(...)` / `print(...)` calls inside the loop — cheap but non-zero at scale.
- No explicit CPU thread control — a single `torch.set_num_threads(4)` (or a
  `OMP_NUM_THREADS` default) would pin it to the measured optimum.

None of these touch the model, the I/O format, or the output schema — they're the kind of
small changes that move CPU latency a lot.
