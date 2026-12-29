"""Cut a layout into tiles with halos, simulate them with a pool of workers, stitch.

Each tile = core (kept) + halo on all sides (simulated, then thrown away). Every tile has
the same padded size (core + 2*halo), so one FFT plan fits all of them.
"""

import queue
import threading
from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class Tile:
    y0: int  # core start (row) in the layout
    x0: int  # core start (column)
    h: int   # core height (smaller than `core` only at the layout's edge)
    w: int   # core width


def make_tiles(shape: tuple[int, int], core: int) -> list[Tile]:
    ny, nx = shape
    return [Tile(y, x, min(core, ny - y), min(core, nx - x))
            for y in range(0, ny, core) for x in range(0, nx, core)]


def cut(layout: np.ndarray, tile: Tile, core: int, halo: int) -> np.ndarray:
    """The (core + 2*halo)^2 window around a tile. Outside the layout = chrome (0)."""
    size = core + 2 * halo
    out = np.zeros((size, size), dtype=np.float32)
    ny, nx = layout.shape
    y_start, x_start = tile.y0 - halo, tile.x0 - halo     # window origin in layout coords
    ya, xa = max(0, y_start), max(0, x_start)              # overlap with the layout
    yb, xb = min(ny, y_start + size), min(nx, x_start + size)
    out[ya - y_start:yb - y_start, xa - x_start:xb - x_start] = layout[ya:yb, xa:xb]
    return out


def paste(image: np.ndarray, tile_image: np.ndarray, tile: Tile, halo: int) -> None:
    """Keep only the core of a simulated tile."""
    image[tile.y0:tile.y0 + tile.h, tile.x0:tile.x0 + tile.w] = \
        tile_image[halo:halo + tile.h, halo:halo + tile.w]


def simulate_tiled(layout: np.ndarray, workers: list[Callable[[np.ndarray], np.ndarray]],
                   core: int = 1024, halo: int = 256,
                   on_tile: Callable[[int, int], None] | None = None) -> np.ndarray:
    """Aerial image of a big layout.

    workers: functions tile_mask -> tile_image (see workers.make_workers). Each runs in
             its own thread and pulls tiles from a shared queue, so faster workers simply
             do more tiles. Tiles write to separate parts of the output: no locks needed.
    on_tile: optional callback(worker_index, tile_count_done) after each tile.
    """
    tiles = make_tiles(layout.shape, core)
    image = np.zeros(layout.shape, dtype=np.float32)
    todo: "queue.Queue[Tile]" = queue.Queue()
    for t in tiles:
        todo.put(t)
    errors: list[BaseException] = []
    done = [0]
    done_lock = threading.Lock()

    def run_worker(index: int, simulate: Callable[[np.ndarray], np.ndarray]) -> None:
        while not errors:
            try:
                t = todo.get_nowait()
            except queue.Empty:
                return
            try:
                paste(image, np.asarray(simulate(cut(layout, t, core, halo))), t, halo)
            except BaseException as e:  # stop everyone and re-raise in the main thread
                errors.append(e)
                return
            with done_lock:
                done[0] += 1
                count = done[0]
            if on_tile is not None:
                on_tile(index, count)

    threads = [threading.Thread(target=run_worker, args=(i, w), daemon=True)
               for i, w in enumerate(workers)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    if errors:
        raise errors[0]
    return image
