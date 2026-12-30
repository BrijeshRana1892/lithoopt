// LithoOpt web page (step 6). Compile with:  npx -p typescript tsc -p lithoopt/web
// Output: lithoopt/web/static/app.js (served by the FastAPI app).

type Mask = { w: number; h: number; data: Uint8Array };
type Rgb = [number, number, number];
interface OpticsIn { na: number; sigma: number; sigma_in: number; threshold: number; dx: number }
interface Info { backend: string; device: string | null; optimizer: boolean; unet: boolean; max_px: number }
interface SimResult {
  width: number; height: number; aerial: string; printed: string;
  contrast: number; max: number; backend: string; seconds: number; xor?: number;
}
interface MaskResult {
  width: number; height: number; mask: string; printed: string;
  xor_before: number; xor_after: number; seconds?: number; note?: string;
}
interface Job {
  status: "queued" | "running" | "done" | "error"; iteration: number; iters: number;
  progress: number; loss: number | null; result: MaskResult | null; error: string | null;
}

const DX = 8; // nm per pixel

function $<T extends HTMLElement = HTMLElement>(id: string): T {
  const el = document.getElementById(id);
  if (!el) throw new Error(`missing #${id}`);
  return el as T;
}

const ui = {
  preset: $<HTMLSelectElement>("preset"),
  grid: $<HTMLSelectElement>("grid"),
  upload: $<HTMLInputElement>("upload"),
  simulate: $<HTMLButtonElement>("simulate"),
  optimize: $<HTMLButtonElement>("optimize"),
  predict: $<HTMLButtonElement>("predict"),
  iters: $<HTMLInputElement>("iters"),
  progress: $<HTMLProgressElement>("progress"),
  status: $("status"),
  backend: $("backend"),
  mask: $<HTMLCanvasElement>("mask"),
  aerial: $<HTMLCanvasElement>("aerial"),
  printed: $<HTMLCanvasElement>("printed"),
  optimized: $<HTMLCanvasElement>("optimized"),
  colorbar: $("colorbar"),
  cbMax: $("cb-max"),
  tooltip: $("tooltip"),
  aerialHint: $("aerial-hint"),
  metrics: $("metrics"),
  optMetrics: $("opt-metrics"),
  optKind: $("opt-kind"),
};
const SLIDERS = ["na", "sigma", "sigma_in", "threshold"] as const;

// --- state ----------------------------------------------------------------------

let mask: Mask = presetMask("lshape", 256);
let aerial: Float32Array | null = null;
let lastSim: { printed: Uint8Array; target: Mask; threshold: number } | null = null;
let lastCorrected: { mask: Uint8Array; printed: Uint8Array; target: Mask } | null = null;
let busy = false;
let unetAvailable = false;
let optimizerAvailable = true;

// --- colors -----------------------------------------------------------------------

const RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"];
const darkQuery = window.matchMedia("(prefers-color-scheme: dark)");

function cssColor(name: string): Rgb {
  return hexRgb(getComputedStyle(document.documentElement).getPropertyValue(name).trim());
}

function hexRgb(hex: string): Rgb {
  const h = hex.replace("#", "");
  return [parseInt(h.slice(0, 2), 16), parseInt(h.slice(2, 4), 16), parseInt(h.slice(4, 6), 16)];
}

/** Ramp stops, low -> high. In dark mode the ramp flips so "no light" stays dark. */
function rampStops(): string[] {
  return darkQuery.matches ? [...RAMP].reverse() : RAMP;
}

/** 256-entry color table, low -> high. */
function heatLut(): Rgb[] {
  const stops = rampStops().map(hexRgb);
  const lut: Rgb[] = [];
  for (let i = 0; i < 256; i++) {
    const t = (i / 255) * (stops.length - 1);
    const k = Math.min(Math.floor(t), stops.length - 2);
    const f = t - k;
    lut.push([0, 1, 2].map((j) => Math.round(stops[k][j] + (stops[k + 1][j] - stops[k][j]) * f)) as Rgb);
  }
  return lut;
}

// --- masks ------------------------------------------------------------------------

function presetMask(name: string, n: number): Mask {
  const d = new Uint8Array(n * n);
  const fill = (y0: number, y1: number, x0: number, x1: number) => {
    for (let y = Math.max(0, y0); y < Math.min(n, y1); y++)
      for (let x = Math.max(0, x0); x < Math.min(n, x1); x++) d[y * n + x] = 1;
  };
  if (name === "lshape") {          // 80 nm wire, 1200 nm arms (same as the step 1 demo)
    const w = 10, a = 150, c = Math.floor((n - a) / 2);
    fill(c, c + a, c, c + w);
    fill(c + a - w, c + a, c, c + a);
  } else if (name === "lines") {    // 160 nm pitch, 80 nm lines
    for (let x = 0; x < n; x++) if (x % 20 < 10) fill(0, n, x, x + 1);
  } else if (name === "contacts") { // 96 nm holes on a 256 nm grid
    for (let y = 0; y < n; y += 32) for (let x = 0; x < n; x += 32) fill(y + 10, y + 22, x + 10, x + 22);
  }
  return { w: n, h: n, data: d };
}

/** 1 where a pixel differs from a 4-neighbor: a 2 px line along every edge. */
function boundary(a: Uint8Array, w: number, h: number): Uint8Array {
  const e = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = y * w + x, v = a[i];
      if ((x > 0 && a[i - 1] !== v) || (x < w - 1 && a[i + 1] !== v) ||
          (y > 0 && a[i - w] !== v) || (y < h - 1 && a[i + w] !== v)) e[i] = 1;
    }
  }
  return e;
}

// --- drawing ----------------------------------------------------------------------

function paint(canvas: HTMLCanvasElement, w: number, h: number, colorAt: (i: number) => Rgb): void {
  if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
  const ctx = canvas.getContext("2d")!;
  const img = ctx.createImageData(w, h);
  for (let i = 0; i < w * h; i++) {
    const c = colorAt(i);
    img.data[4 * i] = c[0]; img.data[4 * i + 1] = c[1]; img.data[4 * i + 2] = c[2]; img.data[4 * i + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
}

function renderMask(preview?: { x0: number; y0: number; x1: number; y1: number }): void {
  const glass = cssColor("--glass"), chrome = cssColor("--chrome");
  paint(ui.mask, mask.w, mask.h, (i) => (mask.data[i] ? glass : chrome));
  if (preview) {
    const ctx = ui.mask.getContext("2d")!;
    ctx.strokeStyle = getComputedStyle(document.documentElement).getPropertyValue("--target");
    ctx.lineWidth = Math.max(1, mask.w / 256);
    ctx.strokeRect(Math.min(preview.x0, preview.x1), Math.min(preview.y0, preview.y1),
                   Math.abs(preview.x1 - preview.x0) + 1, Math.abs(preview.y1 - preview.y0) + 1);
  }
}

function renderBlank(canvas: HTMLCanvasElement, w: number, h: number): void {
  const plate = cssColor("--plate");
  paint(canvas, w, h, () => plate);
}

function renderAerial(): void {
  if (!aerial || !lastSim) return;
  const { w, h } = lastSim.target;
  let vmax = 1e-6;
  for (const v of aerial) vmax = Math.max(vmax, v);
  const lut = heatLut(), edge = cssColor("--target");
  const above = new Uint8Array(w * h);
  for (let i = 0; i < w * h; i++) above[i] = aerial[i] >= lastSim.threshold ? 1 : 0;
  const contour = boundary(above, w, h);
  const I = aerial;
  paint(ui.aerial, w, h, (i) => (contour[i] ? edge : lut[Math.min(255, Math.round((I[i] / vmax) * 255))]));
  ui.colorbar.style.background = `linear-gradient(to top, ${rampStops().join(", ")})`;
  ui.cbMax.textContent = vmax.toFixed(2);
}

function renderPrinted(): void {
  if (!lastSim) return;
  const { w, h, data } = lastSim.target;
  const plate = cssColor("--plate"), printed = cssColor("--printed"), target = cssColor("--target");
  const edge = boundary(data, w, h);
  paint(ui.printed, w, h, (i) => (edge[i] && data[i] ? target : lastSim!.printed[i] ? printed : edge[i] ? target : plate));
}

function renderCorrected(): void {
  if (!lastCorrected) return;
  const { w, h, data } = lastCorrected.target;
  const glass = cssColor("--glass"), chrome = cssColor("--chrome");
  const printedColor = cssColor("--printed"), targetColor = cssColor("--target");
  const pEdge = boundary(lastCorrected.printed, w, h), tEdge = boundary(data, w, h);
  const m = lastCorrected.mask;
  paint(ui.optimized, w, h, (i) => (tEdge[i] ? targetColor : pEdge[i] ? printedColor : m[i] ? glass : chrome));
}

function renderAll(): void {
  renderMask();
  renderAerial();
  renderPrinted();
  renderCorrected();
}

function clearResults(): void {
  aerial = null; lastSim = null; lastCorrected = null;
  for (const c of [ui.aerial, ui.printed, ui.optimized]) renderBlank(c, mask.w, mask.h);
  ui.aerial.dataset.state = "empty";
  ui.optimized.dataset.state = "empty";
  ui.aerialHint.hidden = false;
  ui.metrics.textContent = "";
  ui.optKind.textContent = "from the optimizer or U-Net";
  ui.optMetrics.textContent = "Press Optimize mask or Predict mask with U-Net to see a corrected mask here.";
}

// --- talking to the server ---------------------------------------------------------

function toB64(bytes: Uint8Array): string {
  let s = "";
  for (let i = 0; i < bytes.length; i += 0x8000) s += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  return btoa(s);
}

function fromB64(b64: string): Uint8Array {
  const s = atob(b64);
  const out = new Uint8Array(s.length);
  for (let i = 0; i < s.length; i++) out[i] = s.charCodeAt(i);
  return out;
}

const payload = (m: Mask) => ({ width: m.w, height: m.h, data: toB64(m.data) });
const copyMask = (m: Mask): Mask => ({ w: m.w, h: m.h, data: m.data.slice() });
const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

async function api<T>(path: string, body?: unknown, form?: FormData): Promise<T> {
  const init: RequestInit = form ? { method: "POST", body: form }
    : body !== undefined ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }
    : {};
  const res = await fetch(path, init);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(typeof data.detail === "string" ? data.detail : `The server answered ${res.status}.`);
  return data as T;
}

function readOptics(): OpticsIn {
  const v = (id: string) => parseFloat($<HTMLInputElement>(id).value);
  return { na: v("na"), sigma: v("sigma"), sigma_in: v("sigma_in"), threshold: v("threshold"), dx: DX };
}

function setStatus(text: string, isError = false): void {
  ui.status.textContent = text;
  ui.status.classList.toggle("error", isError);
}

function setBusy(on: boolean): void {
  busy = on;
  ui.simulate.disabled = on;
  ui.optimize.disabled = on || !optimizerAvailable;
  ui.predict.disabled = on || !unetAvailable;
}

function fail(e: unknown): void {
  setStatus(e instanceof Error ? e.message : String(e), true);
}

// --- actions -------------------------------------------------------------------------

async function simulate(): Promise<void> {
  setBusy(true);
  setStatus("Simulating…");
  const target = copyMask(mask), optics = readOptics();
  try {
    const r = await api<SimResult>("/api/simulate", { mask: payload(target), target: payload(target), optics });
    const bytes = fromB64(r.aerial);
    aerial = new Float32Array(bytes.buffer, 0, bytes.byteLength / 4);
    lastSim = { printed: fromB64(r.printed), target, threshold: optics.threshold };
    renderAerial();
    renderPrinted();
    ui.aerialHint.hidden = true;
    ui.aerial.dataset.state = "ready";
    ui.metrics.dataset.xor = String(r.xor);
    ui.metrics.textContent = `${r.xor} pixels print differently from the target. ` +
      `Contrast ${r.contrast.toFixed(2)}, peak intensity ${r.max.toFixed(2)}.`;
    setStatus(`Simulated in ${r.seconds.toFixed(2)} s.`);
  } catch (e) { fail(e); } finally { setBusy(false); }
}

function showCorrected(r: MaskResult, target: Mask, kind: string): void {
  lastCorrected = { mask: fromB64(r.mask), printed: fromB64(r.printed), target };
  renderCorrected();
  ui.optKind.textContent = kind;
  ui.optimized.dataset.state = "ready";
  ui.optMetrics.dataset.xorBefore = String(r.xor_before);
  ui.optMetrics.dataset.xorAfter = String(r.xor_after);
  const fewer = r.xor_before > 0 ? Math.round(100 * (1 - r.xor_after / r.xor_before)) : 0;
  ui.optMetrics.textContent = `Uncorrected mask: ${r.xor_before} pixels off target. ` +
    `Corrected mask: ${r.xor_after} pixels off target (${fewer}% fewer).` + (r.note ? ` ${r.note}` : "");
}

async function optimize(): Promise<void> {
  setBusy(true);
  const target = copyMask(mask);
  const iters = Math.min(500, Math.max(10, parseInt(ui.iters.value, 10) || 80));
  try {
    const { job_id } = await api<{ job_id: string }>("/api/optimize", { target: payload(target), optics: readOptics(), iters });
    ui.progress.value = 0;
    ui.progress.hidden = false;
    setStatus(`Optimizing: iteration 0 of ${iters}.`);
    for (;;) {
      await sleep(250);
      const job = await api<Job>(`/api/jobs/${job_id}`);
      ui.progress.value = job.progress;
      ui.progress.dataset.iteration = String(job.iteration);
      if (job.status === "error") throw new Error(job.error ?? "The optimizer stopped with an error.");
      if (job.status === "done" && job.result) {
        showCorrected(job.result, target, "from the optimizer");
        setStatus(`Optimized the mask in ${iters} iterations.`);
        break;
      }
      setStatus(job.status === "queued" ? "Waiting for another optimization to finish." :
        `Optimizing: iteration ${job.iteration} of ${iters}.`);
    }
  } catch (e) { fail(e); } finally { ui.progress.hidden = true; setBusy(false); }
}

async function predict(): Promise<void> {
  setBusy(true);
  setStatus("Asking the U-Net…");
  const target = copyMask(mask);
  try {
    const r = await api<MaskResult>("/api/predict", { target: payload(target), optics: readOptics() });
    showCorrected(r, target, "predicted by the U-Net");
    setStatus(`U-Net mask in ${(r.seconds ?? 0).toFixed(3)} s.`);
  } catch (e) { fail(e); } finally { setBusy(false); }
}

async function upload(): Promise<void> {
  const file = ui.upload.files?.[0];
  if (!file) return;
  const form = new FormData();
  form.append("file", file);
  try {
    const r = await api<{ width: number; height: number; data: string }>("/api/upload", undefined, form);
    mask = { w: r.width, h: r.height, data: fromB64(r.data) };
    clearResults();
    renderMask();
    setStatus(`Loaded ${file.name} (${r.width} × ${r.height} px).`);
  } catch (e) { fail(e); } finally { ui.upload.value = ""; }
}

function applyPreset(): void {
  mask = presetMask(ui.preset.value, parseInt(ui.grid.value, 10));
  clearResults();
  renderMask();
}

// --- mask editing (drag a rectangle) -------------------------------------------------

function gridPoint(e: PointerEvent, canvas: HTMLCanvasElement): { x: number; y: number } {
  const r = canvas.getBoundingClientRect();
  return {
    x: Math.min(canvas.width - 1, Math.max(0, Math.floor(((e.clientX - r.left) / r.width) * canvas.width))),
    y: Math.min(canvas.height - 1, Math.max(0, Math.floor(((e.clientY - r.top) / r.height) * canvas.height))),
  };
}

let dragStart: { x: number; y: number } | null = null;

ui.mask.addEventListener("pointerdown", (e) => {
  if (busy) return;
  dragStart = gridPoint(e, ui.mask);
  ui.mask.setPointerCapture(e.pointerId);
});
ui.mask.addEventListener("pointermove", (e) => {
  if (!dragStart) return;
  const p = gridPoint(e, ui.mask);
  renderMask({ x0: dragStart.x, y0: dragStart.y, x1: p.x, y1: p.y });
});
ui.mask.addEventListener("pointerup", (e) => {
  if (!dragStart) return;
  const p = gridPoint(e, ui.mask);
  const value = (document.querySelector('input[name="tool"]:checked') as HTMLInputElement).value === "draw" ? 1 : 0;
  for (let y = Math.min(dragStart.y, p.y); y <= Math.max(dragStart.y, p.y); y++)
    for (let x = Math.min(dragStart.x, p.x); x <= Math.max(dragStart.x, p.x); x++) mask.data[y * mask.w + x] = value;
  dragStart = null;
  renderMask();
  if (lastSim) setStatus("The mask changed. Press Simulate to update the results.");
});

// --- hover readout on the aerial image -----------------------------------------------

ui.aerial.addEventListener("pointermove", (e) => {
  if (!aerial || !lastSim) return;
  const p = gridPoint(e, ui.aerial);
  const { w, h } = lastSim.target;
  const value = aerial[p.y * w + p.x];
  ui.tooltip.textContent = `x ${((p.x * DX) / 1000).toFixed(2)} µm, y ${(((h - 1 - p.y) * DX) / 1000).toFixed(2)} µm: ` +
    `I = ${value.toFixed(3)}${value >= lastSim.threshold ? " (prints)" : ""}`;
  ui.tooltip.hidden = false;
  const r = ui.aerial.getBoundingClientRect();
  const left = e.clientX - r.left + 14, top = e.clientY - r.top + 14;
  ui.tooltip.style.left = `${Math.min(left, r.width - ui.tooltip.offsetWidth)}px`;
  ui.tooltip.style.top = `${Math.min(top, r.height - ui.tooltip.offsetHeight)}px`;
});
ui.aerial.addEventListener("pointerleave", () => { ui.tooltip.hidden = true; });

// --- wiring ----------------------------------------------------------------------------

for (const id of SLIDERS) {
  const input = $<HTMLInputElement>(id), out = $(`${id}-out`);
  input.addEventListener("input", () => {
    out.textContent = parseFloat(input.value).toFixed(2);
    if (lastSim) setStatus("Settings changed. Press Simulate to update the results.");
  });
}
ui.preset.addEventListener("change", applyPreset);
ui.grid.addEventListener("change", applyPreset);
ui.upload.addEventListener("change", () => void upload());
ui.simulate.addEventListener("click", () => void simulate());
ui.optimize.addEventListener("click", () => void optimize());
ui.predict.addEventListener("click", () => void predict());
darkQuery.addEventListener("change", renderAll);

async function init(): Promise<void> {
  applyPreset();
  try {
    const info = await api<Info>("/api/info");
    unetAvailable = info.unet;
    ui.backend.textContent = `Simulator: ${info.backend}${info.device ? ` on ${info.device}` : ""}`;
    optimizerAvailable = info.optimizer;
    if (!optimizerAvailable) {
      $<HTMLParagraphElement>("no-torch").hidden = false;
      ui.optimize.title = ui.predict.title = "Needs PyTorch: run LithoOpt on your own computer";
    } else if (!unetAvailable) {
      ui.predict.title = "No trained U-Net yet. Train one with: python -m lithoopt.opt.train";
    }
  } catch {
    ui.backend.textContent = "Simulator not reachable. Start it with: python -m lithoopt.web";
  }
  setBusy(false);
  document.body.dataset.ready = "1";
}

void init();
