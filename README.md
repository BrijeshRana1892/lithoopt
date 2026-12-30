# LithoOpt

A chip lithography simulator, built step by step as a learning project.
Made by Brijesh Rana.

It predicts what a 193 nm immersion scanner prints from a photomask, then
corrects the mask so the print matches the target:

1. **Simulator.** NumPy Abbe imaging with a threshold resist (the ground truth).
2. **Tests.** Physics, symmetry and golden-file tests.
3. **GPU.** Hand-written CUDA kernels with cuFFT: 138× faster than NumPy on a Tesla T4.
4. **Tiling.** Large layouts split into tiles with halos, spread over several GPUs (1.99× on 2 GPUs).
5. **Mask optimizer.** Inverse lithography in PyTorch, plus a U-Net that predicts the corrected mask 180× faster.
6. **Web UI.** Draw or upload a pattern, simulate it, and optimize the mask in the browser.

The plan and each step's pass/fail check are in [SPEC.md](SPEC.md).

**Live demo:** https://lithoopt.vercel.app (simulator only: the optimizer and U-Net
need PyTorch, which is too big for the hosted version, so run them locally).
Redeploy with `npx vercel deploy --prod --yes --project lithoopt`.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,opt,web]"
pytest -q                      # tests
python -m lithoopt.web         # web app at http://127.0.0.1:8000
```

The GPU steps need an NVIDIA GPU: run `bash scripts/run_gpu_checks.sh` on that machine,
or `python scripts/kaggle_gpu_run.py --user <kaggle-username>` to use a free Kaggle GPU.
