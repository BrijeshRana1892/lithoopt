"""Step 6 rows 6a and 6c: the web API returns library results and rejects bad input clearly."""

import base64
import io
import time

import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from lithoopt.backends import get_aerial_image  # noqa: E402
from lithoopt.sim.examples import GOLDEN_DX, golden_masks  # noqa: E402
from lithoopt.web import app as webapp  # noqa: E402

client = TestClient(webapp.app)


def payload(mask: np.ndarray) -> dict:
    u8 = (np.asarray(mask) > 0.5).astype(np.uint8)
    return {"width": u8.shape[1], "height": u8.shape[0], "data": base64.b64encode(u8.tobytes()).decode()}


def decode(b64: str, dtype, shape) -> np.ndarray:
    return np.frombuffer(base64.b64decode(b64), dtype).reshape(shape)


def wire(n: int = 128) -> np.ndarray:
    m = np.zeros((n, n), dtype=np.float32)
    m[n // 2 - 5:n // 2 + 5, 30:n - 30] = 1  # one 80 nm wire
    return m


def test_info():
    r = client.get("/api/info")
    assert r.status_code == 200 and r.json()["backend"] == webapp.BACKEND


@pytest.mark.parametrize("name", sorted(golden_masks()))
def test_simulate_matches_library(name):  # row 6a
    mask = golden_masks()[name]
    r = client.post("/api/simulate", json={"mask": payload(mask), "target": payload(mask)})
    assert r.status_code == 200, r.text
    body = r.json()
    got = decode(body["aerial"], np.float32, mask.shape)
    expected = np.asarray(get_aerial_image(webapp.BACKEND)(mask.astype(np.float32), GOLDEN_DX), dtype=np.float32)
    assert np.abs(got - expected).max() <= 1e-6
    printed = decode(body["printed"], np.uint8, mask.shape)
    assert np.array_equal(printed, (expected >= 0.3).astype(np.uint8))
    assert body["xor"] == int(np.count_nonzero((expected >= 0.3) != (mask > 0.5)))


def test_non_image_upload_is_rejected():  # row 6c
    r = client.post("/api/upload", files={"file": ("notes.txt", b"this is not a picture", "text/plain")})
    assert r.status_code == 400 and "not an image" in r.json()["detail"]


def test_huge_mask_is_rejected():  # row 6c
    r = client.post("/api/simulate", json={"mask": {"width": 5000, "height": 5000, "data": ""}})
    assert r.status_code == 422
    assert "mask.width" in r.json()["detail"] and "1024" in r.json()["detail"]


def test_huge_png_is_rejected():  # row 6c
    from PIL import Image
    buf = io.BytesIO()
    Image.new("L", (5000, 5000)).save(buf, format="PNG")
    r = client.post("/api/upload", files={"file": ("big.png", buf.getvalue(), "image/png")})
    assert r.status_code == 413 and "5000 × 5000" in r.json()["detail"]


def test_bad_na_is_rejected():  # row 6c
    r = client.post("/api/simulate", json={"mask": payload(np.ones((8, 8))), "optics": {"na": 2}})
    assert r.status_code == 422 and r.json()["detail"].startswith("optics.na:")


def test_bad_annulus_and_data_length_are_rejected():
    r = client.post("/api/simulate", json={"mask": payload(np.ones((8, 8))),
                                           "optics": {"sigma": 0.5, "sigma_in": 0.7}})
    assert r.status_code == 422 and "sigma_in must be smaller than sigma" in r.json()["detail"]
    bad = payload(np.ones((8, 8)))
    bad["width"] = 9
    r = client.post("/api/simulate", json={"mask": bad})
    assert r.status_code == 400 and "expected width × height" in r.json()["detail"]


def test_server_keeps_working_after_errors():
    client.post("/api/simulate", json={"mask": {"width": 5000, "height": 5000, "data": ""}})
    r = client.post("/api/simulate", json={"mask": payload(wire(64))})
    assert r.status_code == 200


def test_png_upload_roundtrip():
    from PIL import Image
    mask = wire(64).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(mask * 255).save(buf, format="PNG")
    r = client.post("/api/upload", files={"file": ("wire.png", buf.getvalue(), "image/png")})
    assert r.status_code == 200
    assert np.array_equal(decode(r.json()["data"], np.uint8, mask.shape), mask)


def test_optimize_job_improves_print_and_simulate_still_answers():
    target = wire(128)
    r = client.post("/api/optimize", json={"target": payload(target), "iters": 60})
    assert r.status_code == 200
    job_id = r.json()["job_id"]
    # While the job runs, the server still answers other requests.
    assert client.post("/api/simulate", json={"mask": payload(target)}).status_code == 200
    deadline = time.time() + 120
    while True:
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["status"] in ("done", "error") or time.time() > deadline:
            break
        time.sleep(0.2)
    assert job["status"] == "done", job
    assert job["result"]["xor_after"] < job["result"]["xor_before"]


def test_unknown_job_and_missing_unet(monkeypatch):
    assert client.get("/api/jobs/nope").status_code == 404
    monkeypatch.setattr(webapp, "UNET_PATH", "does/not/exist.pt")
    r = client.post("/api/predict", json={"target": payload(wire(64))})
    assert r.status_code == 503 and "python -m lithoopt.opt.train" in r.json()["detail"]


def test_without_torch_optimizer_and_unet_report_clearly(monkeypatch):
    # A hosted copy (e.g. on Vercel) runs the NumPy simulator without PyTorch.
    monkeypatch.setattr(webapp, "HAS_TORCH", False)
    info = client.get("/api/info").json()
    assert info["optimizer"] is False and info["unet"] is False
    for path in ("/api/optimize", "/api/predict"):
        r = client.post(path, json={"target": payload(wire(64))})
        assert r.status_code == 503 and "PyTorch" in r.json()["detail"]
    assert client.post("/api/simulate", json={"mask": payload(wire(64))}).status_code == 200
