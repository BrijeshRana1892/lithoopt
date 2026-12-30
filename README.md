<p align="center">
  <img src="docs/readme/hero.png" width="100%"
       alt="The word LithoOpt as simulated light on a silicon wafer: an amber glow where light lands and a blue outline where the resist prints. Every corner comes out rounded.">
</p>

<p align="center">
  <b>Chips are printed with light. LithoOpt simulates that light,<br>then redraws the mask so the print comes out right.</b>
</p>

<p align="center">
  <a href="https://lithoopt.vercel.app"><b>Open the live demo</b></a>
&nbsp;&nbsp;|&nbsp;&nbsp;
  <a href="SPEC.md">Read the build plan</a>
&nbsp;&nbsp;|&nbsp;&nbsp;
  <a href="#run-it-yourself">Run it yourself</a>
</p>

<br>

The banner above is a simulation, not a font. Each letter was drawn as a chrome-and-glass photomask with 8 nm pixels, then imaged with 193 nm light through a 1.35 NA water-immersion lens, the setup used to print real chips. The glow shows how much light reaches the wafer; the blue line is where the light-sensitive resist turns. Look at the corners: the lens throws away the fine detail that would make them sharp.

## The problem, and the fix

<p align="center">
  <img src="docs/readme/opc.png" width="100%"
       alt="Four panels. The drawn mask spells Litho. Its print is smeared: the dot of the i is missing and the h runs into the o. The optimizer's mask has hammerheads, notches and specks. Its print spells Litho clearly.">
</p>

Draw "Litho" with 50 nm strokes and the scanner smears it: the dot of the *i* vanishes, the *h* runs into the *o*, and 728 pixels print wrong. The optimizer (inverse lithography) treats every mask pixel as a knob and turns them all by gradient descent. It adds hammerheads, notches and tiny assist shapes that never print themselves, and the same word comes back readable with 240 pixels wrong. The dot still fails: at that size, no mask can get it through the lens.

A U-Net trained on 2000 of these optimizations draws a corrected mask in 6.7 ms, 180 times faster than the optimizer, and prints almost as well.

## Run card

In a chip fab, a run card travels with each batch of wafers and records every measurement along the line. This is LithoOpt's. It was built in six steps, and each step was signed off only when its pass/fail check in [SPEC.md](SPEC.md) passed.

| Step | Operation | Measured | Check |
|:---:|---|---|:---:|
| 1 | NumPy simulator: Fourier optics, Abbe imaging, threshold resist | A 128 nm pitch prints flat gray with straight-on light, and comes back at contrast 0.60 with tilted light | PASS |
| 2 | Test suite: physics laws, symmetries, golden images | 32 tests, 96.5% coverage; all 3 deliberately planted bugs caught | PASS |
| 3 | Hand-written CUDA kernels with cuFFT, bound to Python with pybind11 | 2048 × 2048 mask in 142 ms vs 19.7 s in NumPy, **138× faster**, same answer to 1e-6; 0 memory errors | PASS |
| 4 | Tiles with halos, spread over two GPUs | 16384 × 16384 layout: 2 GPUs **1.99× faster**, identical image | PASS |
| 5 | Inverse lithography in PyTorch, plus a U-Net | Print error cut to 0.31× by the optimizer and 0.32× by the U-Net, **180× faster** | PASS |
| 6 | Web app: FastAPI and a TypeScript canvas | A 512 × 512 mask simulated in 0.14 s, straight from the browser | PASS |

GPU numbers come from two Tesla T4s on Kaggle; the rest from an Apple M5.

## Try it

<p align="center">
  <a href="https://lithoopt.vercel.app">
    <img src="docs/readme/app.png" width="85%"
         alt="The LithoOpt web app: controls on the left; panels for the mask, the aerial image, the print against the target, and the U-Net's corrected mask.">
  </a>
</p>

Pick a pattern or draw your own, move the optics sliders, and watch the print change. The [live demo](https://lithoopt.vercel.app) runs the NumPy simulator. The optimizer and the U-Net need PyTorch, which is too big for the hosted version, so run those locally.

## How the simulation works

1. **Mask.** A grid of glass (1, light passes) and chrome (0, light blocked).
2. **Diffraction.** Light passing the pattern splits into beams. The finer the pattern, the steeper the angle. The math is a Fourier transform.
3. **Lens.** It catches only angles up to its numerical aperture (NA), so it acts as a low-pass filter of radius NA / λ. Angles that miss the lens are lost detail, and that is why corners round.
4. **Illumination.** Light arrives from many directions at once (σ). Each direction forms its own image, and the intensities add up. This is Abbe's method.
5. **Resist.** Wherever the intensity passes a threshold, the pattern prints.

Rule of thumb: the finest pitch that prints is about λ / (NA · (1 + σ)), about 95 nm here.

## Run it yourself

```bash
git clone https://github.com/BrijeshRana1892/lithoopt.git && cd lithoopt
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,opt,web]"

pytest -q                      # the test suite
python scripts/check_step1.py  # any step's pass/fail check
python -m lithoopt.web         # the web app, at http://127.0.0.1:8000
```

The CUDA steps need an NVIDIA GPU. Run `bash scripts/run_gpu_checks.sh` on that machine, or `python scripts/kaggle_gpu_run.py --user <kaggle-username>` to use a free Kaggle GPU from any laptop.

## Inside the repo

| Folder | What it holds |
|---|---|
| `lithoopt/sim` | The NumPy reference simulator, the ground truth for every later version |
| `lithoopt/gpu` | CUDA kernels, cuFFT plans and the pybind11 binding |
| `lithoopt/tile` | Tiler, stitcher and multi-GPU work queue |
| `lithoopt/opt` | PyTorch model, inverse lithography, dataset and U-Net |
| `lithoopt/web` | FastAPI server and TypeScript front end |
| `tests`, `scripts` | The test suite and one check script per step |

<br>

<p align="center">
  <sub>Made by Brijesh Rana. Every image on this page was produced by LithoOpt itself:
  <code>python scripts/make_readme_art.py</code></sub>
</p>
