"""Step 6: FastAPI backend for the LithoOpt web page.

Endpoints (JSON in and out; arrays travel as base64 bytes, row-major, row 0 first):
    GET  /api/info           backend in use, defaults, whether a U-Net is available
    POST /api/simulate       mask + optics -> aerial image, printed image, contrast, XOR
    POST /api/optimize       start an ILT job -> job id
    GET  /api/jobs/{job_id}  job progress and result
    POST /api/predict        U-Net mask for a target
    POST /api/upload         PNG/JPEG file -> binary mask
Everything else serves the static page in ./static.
"""

import base64
import io
import os
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from typing import Literal

import numpy as np
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, model_validator

from ..backends import available_backends, get_aerial_image
from ..sim.metrics import contrast
from ..sim.pupil import Optics
from ..sim.source import annular, conventional

MAX_PX = 1024
MAX_UPLOAD_BYTES = 10 * 2**20
WAVELENGTH = 193.0
STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")
UNET_PATH = os.environ.get("LITHOOPT_UNET", os.path.join("models", "unet.pt"))
UNET_TRAINED_FOR = {"na": 1.35, "sigma": 0.5, "sigma_in": 0.0, "dx": 8.0}

AVAILABLE = available_backends()
BACKEND = os.environ.get("LITHOOPT_BACKEND") or next(
    b for b in ("cuda", "torch", "numpy") if b in AVAILABLE)
aerial_image = get_aerial_image(BACKEND)
# The optimizer and the U-Net need PyTorch. A hosted copy (e.g. on Vercel) may run
# without it, because PyTorch is too big for a small serverless function.
HAS_TORCH = "torch" in AVAILABLE
NO_TORCH = ("{} needs PyTorch, which is not installed on this server. "
            "Run LithoOpt on your own computer (pip install torch) to use it.")

# One GPU, several threads (requests + optimize job): take turns. The optimize job holds
# the lock one iteration at a time, so /api/simulate never waits long.
gpu_lock = threading.Lock()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Warm up at startup (GPU kernels, cached pupils) so the first click is fast."""
    if BACKEND != "numpy":
        for n in (256, 512):
            aerial_image(np.zeros((n, n), dtype=np.float32), 8.0, Optics(WAVELENGTH, 1.35), conventional(0.5))
    yield


app = FastAPI(title="LithoOpt", lifespan=lifespan)


# --- request models -----------------------------------------------------------

class MaskIn(BaseModel):
    width: int = Field(gt=0, le=MAX_PX)
    height: int = Field(gt=0, le=MAX_PX)
    data: str = Field(description="base64 of width*height bytes, 1 = glass, 0 = chrome")

    def array(self) -> np.ndarray:
        try:
            raw = base64.b64decode(self.data, validate=True)
        except ValueError:
            raise HTTPException(400, "Mask data is not valid base64.")
        if len(raw) != self.width * self.height:
            raise HTTPException(400, f"Mask data has {len(raw)} bytes; expected width × height = "
                                     f"{self.width * self.height}.")
        return (np.frombuffer(raw, np.uint8).reshape(self.height, self.width) > 0).astype(np.float32)


class OpticsIn(BaseModel):
    na: float = Field(1.35, gt=0, le=1.4, description="numerical aperture")
    sigma: float = Field(0.5, ge=0, le=1, description="outer source size")
    sigma_in: float = Field(0.0, ge=0, lt=1, description="inner source size (annular)")
    threshold: float = Field(0.3, gt=0, lt=2, description="resist threshold")
    dx: float = Field(8.0, ge=1, le=50, description="pixel size in nm")

    @model_validator(mode="after")
    def check_ring(self):
        if self.sigma_in > 0 and self.sigma_in >= self.sigma:
            raise ValueError("sigma_in must be smaller than sigma")
        return self

    def optics(self) -> Optics:
        return Optics(WAVELENGTH, self.na)

    def source(self) -> np.ndarray:
        return annular(self.sigma_in, self.sigma) if self.sigma_in > 0 else conventional(self.sigma)


class SimulateIn(BaseModel):
    mask: MaskIn
    target: MaskIn | None = None
    optics: OpticsIn = Field(default_factory=OpticsIn)


class OptimizeIn(BaseModel):
    target: MaskIn
    optics: OpticsIn = Field(default_factory=OpticsIn)
    iters: int = Field(80, ge=1, le=500)
    start: Literal["target", "unet"] = "target"


class PredictIn(BaseModel):
    target: MaskIn
    optics: OpticsIn = Field(default_factory=OpticsIn)


@app.exception_handler(RequestValidationError)
async def readable_validation_error(_request: Request, exc: RequestValidationError):
    """Turn pydantic's error list into one readable sentence per problem."""
    parts = []
    for e in exc.errors():
        loc = ".".join(str(p) for p in e["loc"] if p != "body")
        msg = str(e["msg"]).removeprefix("Value error, ")
        parts.append(f"{loc}: {msg}" if loc else msg)
    return JSONResponse(status_code=422, content={"detail": "; ".join(parts)})


# --- helpers ----------------------------------------------------------------------

def b64(array: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(array).tobytes()).decode("ascii")


def xor_count(printed: np.ndarray, target: np.ndarray) -> int:
    return int(np.count_nonzero(printed != (target > 0.5)))


def torch_device() -> str | None:
    if BACKEND != "torch":
        return None
    from ..opt.torch_model import default_device
    return str(default_device())


_unet = {"model": None, "mtime": None}


def get_unet():
    """The trained U-Net, loaded once (reloaded if the file changes); None if missing."""
    if not os.path.exists(UNET_PATH):
        return None
    mtime = os.path.getmtime(UNET_PATH)
    if _unet["model"] is None or _unet["mtime"] != mtime:
        from ..opt.torch_model import default_device
        from ..opt.unet import load_unet
        _unet["model"], _unet["mtime"] = load_unet(UNET_PATH, default_device()), mtime
    return _unet["model"]


def unet_probabilities(target: np.ndarray):
    """U-Net mask probabilities; the target is zero-padded to a multiple of 16 px."""
    import torch
    from ..opt.unet import predict

    unet = get_unet()
    h, w = target.shape
    ph, pw = -h % 16, -w % 16
    padded = np.pad(target, ((0, ph), (0, pw)))
    prob = predict(unet, torch.tensor(padded)[None])[0, :h, :w]
    return prob.cpu()


def print_of(mask: np.ndarray, optics: OpticsIn) -> np.ndarray:
    with gpu_lock:
        image = np.asarray(aerial_image(mask, optics.dx, optics.optics(), optics.source()))
    return image >= optics.threshold


def mask_result(mask: np.ndarray, target: np.ndarray, optics: OpticsIn) -> dict:
    printed = print_of(mask, optics)
    return {
        "width": int(mask.shape[1]), "height": int(mask.shape[0]),
        "mask": b64(mask.astype(np.uint8)), "printed": b64(printed.astype(np.uint8)),
        "xor_after": xor_count(printed, target),
        "xor_before": xor_count(print_of(target, optics), target),
    }


# --- endpoints --------------------------------------------------------------------

@app.get("/api/info")
def info():
    return {"backend": BACKEND, "device": torch_device(), "optimizer": HAS_TORCH,
            "unet": HAS_TORCH and os.path.exists(UNET_PATH),
            "unet_trained_for": UNET_TRAINED_FOR, "max_px": MAX_PX, "wavelength": WAVELENGTH,
            "defaults": OpticsIn().model_dump()}


@app.post("/api/simulate")
def simulate(req: SimulateIn):
    mask = req.mask.array()
    target = req.target.array() if req.target else None
    if target is not None and target.shape != mask.shape:
        raise HTTPException(400, "Target and mask must have the same size.")
    t = time.perf_counter()
    with gpu_lock:
        image = np.asarray(aerial_image(mask, req.optics.dx, req.optics.optics(), req.optics.source()),
                           dtype=np.float32)
    seconds = time.perf_counter() - t
    printed = image >= req.optics.threshold
    out = {
        "width": req.mask.width, "height": req.mask.height,
        "aerial": b64(image), "printed": b64(printed.astype(np.uint8)),
        "contrast": contrast(image), "max": float(image.max()),
        "backend": BACKEND, "seconds": seconds,
    }
    if target is not None:
        out["xor"] = xor_count(printed, target)
    return out


JOBS: dict[str, dict] = {}
JOBS_LOCK = threading.Lock()
EXECUTOR = ThreadPoolExecutor(max_workers=1)  # one optimization at a time; others queue
MAX_JOBS_KEPT = 20


def run_job(job_id: str, target: np.ndarray, req: OptimizeIn) -> None:
    job = JOBS[job_id]
    job["status"] = "running"
    try:
        import torch
        from ..opt.ilt import optimize
        from ..opt.torch_model import get_model

        model = get_model(target.shape, req.optics.dx, req.optics.optics(), req.optics.source())
        init = None
        if req.start == "unet":
            with gpu_lock:
                init = unet_probabilities(target)

        def progress(i: int, loss: float) -> None:
            job["iteration"], job["loss"] = i, loss

        mask = optimize(torch.tensor(target), model, iters=req.iters, init_mask=init,
                        threshold=req.optics.threshold, callback=progress, lock=gpu_lock)
        job["result"] = mask_result(mask.cpu().numpy().astype(np.float32), target, req.optics)
        job["status"] = "done"
    except Exception as e:  # report to the page instead of failing silently
        job["status"], job["error"] = "error", f"{type(e).__name__}: {e}"


@app.post("/api/optimize")
def start_optimize(req: OptimizeIn):
    if not HAS_TORCH:
        raise HTTPException(503, NO_TORCH.format("Optimizing"))
    if req.start == "unet" and get_unet() is None:
        raise HTTPException(503, f"No trained U-Net at {UNET_PATH}. Train one with: python -m lithoopt.opt.train")
    target = req.target.array()
    job_id = uuid.uuid4().hex[:12]
    with JOBS_LOCK:
        JOBS[job_id] = {"status": "queued", "iteration": 0, "iters": req.iters, "loss": None,
                        "result": None, "error": None}
        for old in list(JOBS)[:-MAX_JOBS_KEPT]:
            if JOBS[old]["status"] in ("done", "error"):
                del JOBS[old]
    EXECUTOR.submit(run_job, job_id, target, req)
    return {"job_id": job_id}


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str):
    job = JOBS.get(job_id)
    if job is None:
        raise HTTPException(404, "No job with that id. It may have finished long ago; start a new one.")
    return {**job, "progress": job["iteration"] / job["iters"]}


@app.post("/api/predict")
def predict_mask(req: PredictIn):
    if not HAS_TORCH:
        raise HTTPException(503, NO_TORCH.format("The U-Net"))
    if get_unet() is None:
        raise HTTPException(503, f"No trained U-Net at {UNET_PATH}. Train one with: python -m lithoopt.opt.train")
    target = req.target.array()
    t = time.perf_counter()
    with gpu_lock:
        prob = unet_probabilities(target)
    seconds = time.perf_counter() - t
    mask = (prob.numpy() > 0.5).astype(np.float32)
    out = mask_result(mask, target, req.optics)
    out["seconds"] = seconds
    settings = req.optics.model_dump()
    if any(abs(settings[k] - v) > 1e-9 for k, v in UNET_TRAINED_FOR.items()):
        out["note"] = ("The U-Net was trained for NA 1.35, σ 0.5 and 8 nm pixels, "
                       "so for other settings its mask is only a rough guess.")
    return out


@app.post("/api/upload")
async def upload(file: UploadFile = File(...)):
    raw = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "The file is larger than 10 MB.")
    from PIL import Image, UnidentifiedImageError
    try:
        img = Image.open(io.BytesIO(raw))
        w, h = img.size
    except (UnidentifiedImageError, OSError):
        raise HTTPException(400, f"{file.filename or 'That file'} is not an image. Upload a PNG or JPEG.")
    if w > MAX_PX or h > MAX_PX:
        raise HTTPException(413, f"The image is {w} × {h} px; the limit is {MAX_PX} × {MAX_PX} px.")
    try:
        gray = np.asarray(img.convert("L"), dtype=np.uint8)
    except OSError:
        raise HTTPException(400, f"{file.filename or 'That file'} could not be decoded.")
    mask = (gray > 127).astype(np.uint8)  # bright = glass
    return {"width": w, "height": h, "data": b64(mask)}


app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")
