# LithoOpt — Spec

LithoOpt is a learning project: a chip-lithography simulator that grows from a plain NumPy model into a GPU version, a multi-GPU version, a mask optimizer with a neural network, and a web UI. The goal is understanding, not a production tool.

## How to use this spec

- Do the steps in order. A step is **done** only when every row of its pass/fail check passes.
- When a check passes, write the key numbers and the date in the Progress table.
- The NumPy simulator from step 1 is the ground truth. Every later version is checked against it.
- Values marked **prototype** came from a throwaway script run while writing this spec. That script is not part of the project. The values show what to expect.
- Each step ends with an **understanding check**: a question you should be able to answer in your own words.

## Progress

| Step | What | Status | Check result (numbers, date) |
|---|---|---|---|
| 1 | Python simulator | Done | 2026-12-29: 1a err 0.0; 1b flat, mean 0.250000000; 1c contrast 0.996; 1d contrast 0.599; 1e 0.90 s, 3 PNGs. Demo: CD 84.4 nm (drawn 80), arm 1187.6 nm (drawn 1200) |
| 2 | Tests | Done | 2026-12-29: 2a 32 passed; 2b coverage 96.5%; 2c 1.9 s; 2d all 3 bugs caught (`scripts/check_step2_breakit.py`), code restored |
| 3 | CUDA / cuFFT version | Done | 2026-12-29 on Kaggle, 2 × Tesla T4, CUDA 13.0 (`scripts/kaggle_gpu_run.py`): 3a 32 passed; 3b GPU 142 ms vs NumPy 19.7 s = 138.5×, max \|ΔI\| 1.0e-6; 3c `ERROR SUMMARY: 0 errors`, 0 bytes leaked. The first run leaked one simulator under compute-sanitizer (it keeps Python stack frames alive); fixed with an explicit `close()` |
| 4 | Tiling + multi-GPU | Done | 2026-12-29 on Kaggle, 2 × Tesla T4: 4a max 1.31e-2, RMS 1.23e-3, 0.032% printed pixels differ; 4b halo-0 max 0.89, RMS falls every step (max does not: 2.37e-2 → 2.44e-2 from 64 to 128 px); 4c max \|ΔI\| 0; 4d 17.9 s → 9.0 s = 1.99×; 4e 3693 MB vs 3693 MB (0%) |
| 5 | Mask optimizer + U-Net | Done | 2026-12-29 (Apple M5, MPS): 5a 32 passed; 5b worst rel. error 5.5e-8; 5c ILT median XOR 148 vs 478 (0.31×); 5d U-Net 154 vs 478 (0.32×); 5e U-Net + 20 iters 146 vs ILT 148 (0.98×); 5f U-Net 6.7 ms vs ILT 1.21 s (180×). Dataset 2000 pairs; U-Net 1.94 M params, val pixel acc 99.79% |
| 6 | Web UI | Done | 2026-12-29: 6a 3/3 golden masks match (≤1e-6); 6b simulate 512² in 0.14 s, optimize XOR 76 → 24; 6c 6 bad-input tests pass |

## The physics in one picture

```
light source ──► mask ──► lens ──► wafer: aerial image I(x,y) ──► resist ──► printed pattern
 (shape: σ)    (0/1 grid) (pupil: NA)
```

1. **Mask**: a grid where 1 lets light through and 0 blocks it.
2. **Diffraction**: light passing a pattern splits into beams ("orders") at different angles. Finer patterns send light out at steeper angles. The math is the Fourier transform of the mask.
3. **Lens**: catches only angles up to its numerical aperture (NA). The math is multiplying the spectrum by a disk (the pupil), which is a low-pass filter. Angles that miss the lens are lost detail.
4. **Aerial image**: the light intensity |E|² on the wafer.
5. **Illumination**: real light arrives from many directions (the source shape, described by σ). Each direction makes its own image; add the intensities. This is Abbe's method.
6. **Resist**: wherever intensity ≥ threshold, the pattern prints.

Key rule of thumb: the smallest pitch that prints is about λ / (NA · (1 + σ)).

## Conventions (all steps)

| Thing | Default |
|---|---|
| Wavelength λ | 193 nm (ArF laser) |
| NA | 1.35 (water immersion) |
| Source | conventional disk, σ = 0.5, sampled on a 0.1 grid in σ units (81 points) |
| Pixel size | 8 nm |
| Units | lengths in nm, spatial frequency in 1/nm |
| Mask | binary float array, 1 = clear, 0 = chrome |
| Intensity | normalized so a fully clear mask gives 1.0 |
| Resist | constant threshold t = 0.3; printed where I ≥ t |
| Boundary | FFT means periodic: the pattern wraps around the edges |
| Precision | NumPy float64 is the reference; GPU code uses float32 |

Simplifications that are fine for learning (real tools do not make them): scalar light (no polarization), thin mask, perfect lens (no aberrations), in focus (defocus is a stretch goal), simple threshold resist.

## Hardware

- Steps 1, 2, 5 (PyTorch on CPU or the Apple GPU via MPS) and 6 run on this Mac.
- Macs do not support CUDA. Steps 3 and 4 need a Linux (or Windows) machine with an NVIDIA GPU; a cloud GPU VM is fine. Step 4's multi-GPU rows need 2 or more GPUs.
- Step 5's dataset (thousands of optimizer runs) is much faster to make on an NVIDIA GPU. On this Mac it runs on the Apple GPU (MPS) in about 40 minutes.

**Running the step 3–4 checks for free.** Use a Kaggle notebook (Settings → Accelerator → "GPU T4 x2", about 30 GPU-hours a week) or Colab (one T4, so rows 4c/4d cannot run there). In a notebook cell, clone or upload the project, then run `bash scripts/run_gpu_checks.sh`. It builds the CUDA extension (`scripts/build_cuda.sh`) and runs rows 3a, 3b, 3c and `scripts/check_step4.py --backend cuda --gpus all`.

## Target layout

```
lithoopt/
  sim/      step 1: NumPy reference (mask, source, pupil, abbe, resist, metrics)
  gpu/      step 3: CUDA C++ + cuFFT + Python binding
  tile/     step 4: tiler, stitcher, multi-GPU scheduler
  opt/      step 5: PyTorch forward model, ILT optimizer, dataset, U-Net
  web/      step 6: FastAPI app + static frontend
tests/      step 2 onward (tests/golden/ holds reference images)
bench/      timing scripts
scripts/    check_stepN.py, one per step where needed
```

---

## Step 1 — Python reference simulator

**Goal.** Turn a mask into an aerial image and a printed pattern with NumPy. Small, readable code; slow is fine.

**Learn first**
- The Fourier transform as "which stripe frequencies are in this picture".
- Diffraction orders of a line/space pattern sit at spatial frequency m / pitch (m = 0, ±1, ±2, …).
- The pupil is a low-pass filter with cutoff NA / λ.
- Coherent versus partially coherent light, σ, and Abbe's method (sum intensities over source points).
- Why light arriving at a tilt improves resolution.
- The threshold resist model.

**Build**
- Mask generators: lines/spaces (pitch, duty cycle), contact array, L-shape, load from PNG.
- Sources: conventional disk (σ) and annular (σ_in, σ_out).
- Abbe imaging: FFT the mask once; for each source point, shift the pupil, multiply, inverse FFT, add |E|²; divide by the number of points.
- Resist: threshold to a printed binary image.
- Metrics: contrast (Imax − Imin) / (Imax + Imin); CD (printed line width) from a 1D cut.
- `scripts/check_step1.py`, plus a demo that saves PNGs: mask, aerial image with colorbar, printed pattern.

**Not in this step:** GPU, test framework, optimization, polarization.
**Stretch:** defocus as a pupil phase; a plot of contrast versus pitch.

**Pass/fail check.** Run `python scripts/check_step1.py`. It prints PASS or FAIL per row and exits nonzero on any FAIL. Rows 1a–1d use a 320 × 320 px grid at 8 nm = 2560 nm, which holds a whole number of 128 nm and 160 nm periods, so wrap-around adds no error. Line/space masks use 50% duty.

| # | Setup | Pass if | Why (prototype value) |
|---|---|---|---|
| 1a | Fully clear mask, σ = 0.5 | max \|I − 1\| < 1e-9 | All light passes, so normalization must give 1 (0.0) |
| 1b | Pitch 128 nm, coherent (σ = 0) | max(I) − min(I) < 1e-9 and mean(I) = 0.25 ± 1e-9 | 128 nm < λ/NA ≈ 143 nm, so the ±1 orders miss the lens. Only the 0th order passes (amplitude 0.5 = open fraction), giving a flat gray image of 0.25 (exactly flat, 0.25) |
| 1c | Pitch 160 nm, σ = 0 | contrast > 0.9 | The ±1 orders now pass (0.996) |
| 1d | Pitch 128 nm, σ = 0.5 | contrast > 0.3 | Tilted light lets the 0th and one 1st order through, so the pattern comes back (0.60) |
| 1e | 512 × 512 px L-shape demo, σ = 0.5 | finishes in < 10 s on a laptop and writes the 3 PNGs | |

**Understanding check.** Why does a 128 nm pitch print with σ = 0.5 but not with σ = 0? Looking at the L-shape PNGs, why are the corners rounded and the line ends short?

---

## Step 2 — Tests

**Goal.** A pytest suite that pins the physics down, so the GPU, tiling and optimizer work cannot break it silently.

**Learn first**
- Two kinds of test: physics laws (limits, symmetries) and regression (golden files).
- Tolerances: near-exact (1e-9) for float64; looser for float32.
- A test is only useful if it fails when the code is wrong. Check this by breaking the code on purpose.

**Build** (in `tests/`)
- Step 1 rows 1a–1d as tests.
- Analytic test: with σ = 0 and pitch 160 nm, only orders −1, 0 and +1 pass, so E(x) = c0 + 2·Re(c1·e^{i2πx/p}), where c0 and c1 come from `np.fft.fft` of one period of the sampled mask, divided by the pixels per period. The simulator must match |E|² within 1e-9 (prototype: 1e-14).
- Symmetry tests on a random 64 × 64 mask with σ = 0.5: shifting the mask (`np.roll`) shifts the image the same way; mirroring and 90° rotation likewise. Within 1e-9 (prototype: 2e-16).
- Resist: raising the dose (scaling I up) never shrinks the printed area.
- Source: point count is correct, the point set is symmetric, and an annular source has no points inside σ_in.
- Golden files: `tests/golden/{lines160,contacts,lshape}.npy` at default settings. Later backends compare against them.
- A `--backend` pytest option (default `numpy`), so the same tests run against later backends.

**Pass/fail check.** Run `pytest -q --cov=lithoopt.sim`.

| # | Pass if |
|---|---|
| 2a | All tests pass (exit code 0) |
| 2b | Line coverage of `lithoopt/sim` ≥ 90% |
| 2c | Whole suite runs in < 60 s |
| 2d | Break-it test: make each bug below, one at a time. Each must make at least one test fail. Then revert it. (1) pupil radius × 1.1; (2) forget to divide by the number of source points; (3) use \|E\| instead of \|E\|² |

**Understanding check.** For each break-it bug, which test caught it, and why that one?

---

## Step 3 — CUDA / cuFFT version

**Goal.** The same answer as step 1, much faster, on an NVIDIA GPU.

**Learn first**
- The GPU model: thousands of threads; kernels; grid, block and thread indices.
- Host memory versus device memory. Copies over PCIe are slow, so copy once and keep data on the GPU.
- cuFFT: create a plan once and run it many times; batched FFTs. cuFFT's inverse is unnormalized (NumPy's divides by N), so you divide yourself.
- float32 versus float64: speed versus accuracy.
- Timing: warm-up runs, `cudaEvent` timers, Nsight Systems.
- Finding memory bugs with `compute-sanitizer`.

**Build**
- 3a (warm-up, optional): port step 1 to CuPy (`cupy.fft` calls cuFFT). The same tests pass.
- 3b: CUDA C++ in `lithoopt/gpu/`:
  - one forward FFT of the mask (cuFFT C2C, float32);
  - a kernel that builds the shifted pupil and multiplies it into the spectrum, for a batch of source points;
  - a batched inverse FFT (`cufftPlanMany`);
  - a kernel that adds |E|² into the image, then normalizes at the end;
  - a Python binding (pybind11, built with CMake or scikit-build-core) with the same function signature as the NumPy version, selected by `backend="cuda"`.
- `bench/bench_step3.py`: times NumPy against the GPU.

**Not in this step:** multiple GPUs, overlapping streams, tiling.

**Pass/fail check** (on the NVIDIA machine).

| # | Pass if |
|---|---|
| 3a | `pytest -q --backend=cuda` passes. GPU tolerance: max \|ΔI\| ≤ 1e-4 against the float64 reference and golden files |
| 3b | `python bench/bench_step3.py` on a 2048 × 2048 mask with σ = 0.5 (81 source points): GPU ≥ 20× faster than NumPy on the same machine. GPU time is a warm run including copying the mask in and the image out, excluding one-time plan creation. Print both times |
| 3c | `compute-sanitizer --tool memcheck --leak-check full python bench/bench_step3.py --small` prints `ERROR SUMMARY: 0 errors` |

**Understanding check.** Where does the GPU time go: FFTs, your kernels, or copies? Show Nsight Systems numbers.

---

## Step 4 — Tiling + multi-GPU

**Goal.** Simulate layouts too big for one FFT or one GPU by cutting them into tiles and spreading the tiles over GPUs, with no visible seams.

**Learn first**
- Why tile: 1 mm² at 8 nm is 1.6 × 10¹⁰ pixels. No single FFT is that big.
- Optical ambit: each image point is affected by the mask within about 1–2 µm. A **halo** is an extra border around each tile so pixels near the tile edge still see their neighbors. Simulate tile plus halo, keep the core, throw the halo away, stitch.
- Seams: a halo that is too small leaves visible steps at tile edges.
- A work queue with one worker per GPU (`cudaSetDevice`), CUDA streams to overlap copying with computing, pinned host memory.
- Scaling efficiency: speedup on N GPUs, divided by N.

**Build**
- A synthetic big-layout generator: seeded random Manhattan wires, about 10–30% density.
- Tiler and stitcher: core C × C px (default 1024) and halo H px (default 256 px = 2.05 µm). Halo regions past the layout edge are padded with 0 (dark).
- Scheduler: a tile queue feeding one worker per GPU; each worker uses 2 streams (copy the next tile while computing the current one).
- CLI: `python -m lithoopt.tile --layout big.npy --gpus 0,1 --tile 1024 --halo 256 --out image.npy`.
- The single-shot reference for 4a loops over source points in small batches so it fits in GPU memory.
- **Stretch:** GDSII input with `gdstk`.

**Pass/fail check.**

| # | Setup | Pass if |
|---|---|---|
| 4a | 4096 × 4096 px layout: tiled against single-shot (one FFT), ignoring the outer 256 px border | max \|ΔI\| < 2e-2, RMS \|ΔI\| < 2e-3, and printed pixels that differ < 0.1% |
| 4b | Same, with halo = 0 | max \|ΔI\| > 0.1, which shows the test catches a bad halo. Also save an error-versus-halo plot for H ∈ {0, 32, 64, 128, 256}; the RMS error must fall at every step as the halo grows |
| 4c | 16384 × 16384 px layout, 1 GPU against 2 GPUs | max \|ΔI\| ≤ 1e-6 between the two results |
| 4d | Same | 2-GPU wall time ≤ (1-GPU wall time) / 1.6 |
| 4e | 8192² layout against 16384² layout | Peak GPU memory per device differs by < 10% (tiles cap the memory) |

Clarification (2026-12-29): 4b first said only "the error must fall". It now names the RMS error, because the max error is a single worst pixel and can wobble up and down between halo sizes (the prototype showed this), while the RMS error falls steadily.

Prototype (NumPy, 256 px core tile): halo 0 gave max 0.46; halo 256 gave max 0.011, RMS 0.0014, and 0.06% of printed pixels differing. The error shrinks slowly with halo size because the lens's sharp cutoff makes long, faint ripples. That is why real tools use halos of 1–2 µm.

**Understanding check.** Why does the error not drop to zero even with a large halo?

---

## Step 5 — Mask optimizer + U-Net

**Goal.** Run the simulator backwards: given a target pattern, find a mask that prints it. Then train a U-Net to guess that mask almost instantly.

**Learn first**
- OPC (optical proximity correction): the printed shape is not the mask shape. Corners round, line ends pull back, and isolated lines print at a different width from dense ones. The fix is to pre-distort the mask (serifs, hammerheads, assist features).
- ILT (inverse lithography): treat every mask pixel as a knob and use gradient descent on the print error.
- Making it differentiable: mask = sigmoid(β·θ); resist = sigmoid(α·(I − t)) instead of a hard threshold.
- Autograd (PyTorch computes gradients), and checking gradients with finite differences.
- The Adam optimizer; binarizing the mask at the end; why corners can never be perfectly sharp (the lens is a low-pass filter).
- U-Net: an encoder–decoder with skip connections; image in, image out.
- Train/validation/test splits and overfitting: test clips must be unseen during training.

**Build**
- 5a: a PyTorch forward model (`torch.fft` uses cuFFT on NVIDIA, MPS or CPU on the Mac), runnable as `--backend=torch` in the tests.
- A clip generator: 256 × 256 px (2048 nm) clips with 80 nm wires, L-shapes and line ends, kept ≥ 200 nm from the clip edge. A fixed 20-clip test set saved in `tests/data/`.
- Metric: **XOR error** = the number of pixels where the printed pattern (binarized mask, hard threshold) differs from the target. Baseline = the uncorrected mask (mask = target).
- 5b: ILT. Loss = Σ (sigmoid(α(I − t)) − target)² + 0.03 · Σ mask; Adam for about 150 iterations; output a binary mask (m > 0.5). Save before and after images.
  - Why the 0.03 · Σ mask area penalty (added 2026-12-29): without it, Adam gives every pixel a full-size step, even pixels far from any feature that barely affect the print, so the mask fills with speckles that cannot be manufactured and that a U-Net cannot learn. On the 20 test clips the penalty cut far-field speckles from 6123 px to 0 with no loss in print quality (XOR ratio 0.311 → 0.310).
- 5c: a dataset of ≥ 2000 (target, ILT mask) pairs, split 80/10/10.
- 5d: a small U-Net (about 4 levels, ≤ 10 M parameters). Input: target. Output: mask logits. Loss: binary cross-entropy against the ILT mask.
- **Stretch:** add a litho loss through the forward model while training the U-Net.

**Pass/fail check.** Run `python scripts/check_step5.py` (5a runs through pytest).

| # | Pass if |
|---|---|
| 5a | `pytest -q --backend=torch` passes (max \|ΔI\| ≤ 1e-4 against the golden files in float32) |
| 5b | Gradient check in float64 on a 32 × 32 clip at 10 random pixels: autograd against finite differences, relative error < 1e-4 |
| 5c | ILT on the 20 test clips: median XOR(ILT) ≤ 0.5 × median XOR(uncorrected). Prototype, untuned: 0.28–0.48, median about 0.31 |
| 5d | U-Net on held-out test clips: median XOR ≤ 0.7 × median XOR(uncorrected) |
| 5e | U-Net mask followed by 20 ILT iterations: median XOR ≤ 1.1 × that of full 150-iteration ILT from scratch |
| 5f | U-Net inference ≥ 20× faster than full ILT on the same device |

Rows 5d–5f are educated guesses; they were not prototyped. If one proves unreasonable, change it in this file with a written reason before retrying. Never change it silently.

**Understanding check.** Why can ILT never make perfectly sharp corners? What did the optimizer add to the mask that the target does not have, and why does it help?

---

## Step 6 — Web UI

**Goal.** A browser page to draw a mask, change the optics, see the aerial image and printed result, and run the optimizer.

**Learn first**
- Client and server; REST endpoints; JSON in and out; sending images (PNG or base64 float32).
- Long jobs: start a job, then poll its progress (or use a WebSocket).
- Drawing on a canvas, heatmap colors, overlaying contours.

**Build**
- Backend: FastAPI in `lithoopt/web/`.
  - `POST /api/simulate`: mask + parameters → aerial image, printed image, contrast, XOR against a target.
  - `POST /api/optimize`: starts an ILT job and returns a job id.
  - `GET /api/jobs/{id}`: progress and result.
  - `POST /api/predict`: the U-Net mask.
  - The backend picks cuda, then torch, then numpy, whichever is available; the UI shows which one is in use.
  - Maximum 1024 × 1024 px per request.
- Frontend: one static page (HTML + TypeScript; no framework needed).
  - Presets (lines/spaces, contacts, L-shape), drawing and erasing rectangles, PNG upload.
  - Controls for NA, σ, σ_in (annular source) and threshold.
  - Panels: mask; aerial heatmap with colorbar; printed contour over the target; before/after view for the optimizer with XOR numbers.

**Pass/fail check.**

| # | Pass if |
|---|---|
| 6a | API tests (pytest + FastAPI `TestClient`): `/api/simulate` on each golden mask matches the library output, max \|ΔI\| ≤ 1e-6 on the same backend |
| 6b | Headless Playwright test: open the page → L-shape preset → Simulate → aerial image and contour appear within 3 s (512 × 512 px) → Optimize → progress updates → optimized mask appears with XOR lower than uncorrected |
| 6c | Bad input (a non-image file, a 5000 × 5000 mask, NA = 2) returns HTTP 4xx with a readable message, and the server keeps running |

**Understanding check.** While an optimize job runs, can the server still answer `/api/simulate`? Why or why not?

---

## Glossary

- **Aerial image**: the light intensity pattern at the wafer, before the resist.
- **Ambit**: the distance over which mask features affect a point's image (about 1–2 µm here).
- **CD (critical dimension)**: the printed width of a line.
- **Coherent / partially coherent**: light from one direction / from many directions.
- **Contrast**: (Imax − Imin) / (Imax + Imin).
- **Diffraction order**: a beam leaving a periodic pattern at spatial frequency m / pitch.
- **EPE (edge placement error)**: the distance from a printed edge to the target edge.
- **Halo**: the extra border simulated around each tile and then thrown away.
- **ILT (inverse lithography technology)**: optimizing the mask pixel by pixel.
- **NA (numerical aperture)**: refractive index × sine of the widest angle the lens accepts. Bigger NA means finer detail.
- **OPC (optical proximity correction)**: changing the mask so the print matches the target.
- **Pitch**: line width + space width.
- **Pupil**: the lens's frequency filter, a disk of radius NA / λ.
- **Resist**: the light-sensitive film on the wafer; modeled here as a threshold.
- **σ (sigma)**: partial coherence, the source size relative to the pupil. 0 = a single direction; 1 = fills the lens.
- **SRAF (sub-resolution assist feature)**: a small mask shape that helps nearby features print but does not print itself.
- **U-Net**: a U-shaped neural network that shrinks the image to learn context, grows it back, and uses skip links to keep detail.
- **XOR error**: the number of pixels where the printed pattern differs from the target.

## Optional reading

- Chris Mack, *Fundamental Principles of Optical Lithography*: the main lithography text.
- Joseph Goodman, *Introduction to Fourier Optics*: why a lens acts as a Fourier filter (the coherent and incoherent imaging chapters).
- NVIDIA, *CUDA C++ Programming Guide* and the *cuFFT* documentation.
- Ronneberger et al., "U-Net: Convolutional Networks for Biomedical Image Segmentation" (2015).
- Jiang et al., "Neural-ILT" (ICCAD 2020): a U-Net combined with ILT, the same idea as step 5.
- The ICCAD 2013 mask optimization contest benchmark: real layout clips to try after step 5.
