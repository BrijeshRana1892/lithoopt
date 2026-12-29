"""Step 6 row 6b: drive the real page in headless Chromium.

Run with:  pytest -m e2e tests/e2e      (needs: python -m playwright install chromium)
"""

import os
import socket
import subprocess
import sys
import time
import urllib.request

import pytest

pytestmark = pytest.mark.e2e
sync_api = pytest.importorskip("playwright.sync_api")

OUT = os.path.join("out", "step6")


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def server():
    port = free_port()
    proc = subprocess.Popen([sys.executable, "-m", "lithoopt.web", "--port", str(port)],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    url = f"http://127.0.0.1:{port}"
    deadline = time.time() + 90
    while True:
        try:
            urllib.request.urlopen(url + "/api/info", timeout=1)
            break
        except OSError:
            if time.time() > deadline or proc.poll() is not None:
                proc.kill()
                pytest.fail("web server did not start")
            time.sleep(0.3)
    yield url
    proc.terminate()
    proc.wait(timeout=10)


def test_l_shape_simulate_then_optimize(server):
    os.makedirs(OUT, exist_ok=True)
    with sync_api.sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1400, "height": 1050})
        page.goto(server)
        page.wait_for_selector("body[data-ready='1']")
        page.select_option("#grid", "512")
        page.select_option("#preset", "lshape")

        t = time.perf_counter()
        page.click("#simulate")
        page.wait_for_selector("#aerial[data-state='ready']", timeout=15000)
        seconds = time.perf_counter() - t
        print(f"simulate 512 x 512: {seconds:.2f} s")
        assert seconds < 3.0
        assert int(page.get_attribute("#metrics", "data-xor")) > 0

        page.fill("#iters", "60")
        page.click("#optimize")
        page.wait_for_function(
            "Number(document.querySelector('#progress').dataset.iteration || 0) > 0", timeout=60000)
        page.wait_for_selector("#optimized[data-state='ready']", timeout=180000)
        before = int(page.get_attribute("#opt-metrics", "data-xor-before"))
        after = int(page.get_attribute("#opt-metrics", "data-xor-after"))
        print(f"XOR uncorrected {before}, optimized {after}")
        assert after < before

        page.mouse.move(*_center(page, "#aerial"))  # show the hover readout in the screenshot
        page.screenshot(path=os.path.join(OUT, "ui_light.png"), full_page=True)
        page.emulate_media(color_scheme="dark")
        page.wait_for_timeout(300)
        page.screenshot(path=os.path.join(OUT, "ui_dark.png"), full_page=True)
        browser.close()


def _center(page, selector):
    box = page.locator(selector).bounding_box()
    return box["x"] + box["width"] * 0.42, box["y"] + box["height"] * 0.55
