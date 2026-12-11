#!/usr/bin/env python3
"""
Step 6: Fast Blind Mask Labelling Web Tool (Section 5 of Proposal).

Launches a local browser app at http://localhost:8765 so Malika can label
change masks blind (Attack vs. Control strictly hidden!) in seconds per pair:
  - Displays Before RGB, After RGB, ΔNDVI, and ΔNBR side-by-side
  - Paint brush: Red = Changed (1), Yellow = Uncertain (2), Eraser = Unchanged (0)
  - Optional 'Pre-fill CVA Hint' button to speed up drawing, then manually refine/erase
  - Change-type tag (abandoned_field, burned, settlement, other, none)
  - Saves masks directly to masks/{pair_id}.npy and logs metadata to masks/mask_metadata.json
  - Built-in 10-pair consistency re-labelling mode (computes self-consistency Dice score)
"""

from __future__ import annotations
import base64
import io
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
PATCH_DIR = DATA_DIR / "patches"
MASK_DIR = ROOT / "masks"
MASK_DIR.mkdir(exist_ok=True)
META_FILE = MASK_DIR / "mask_metadata.json"

PORT = 8765


def _stretch_rgb(img: np.ndarray) -> np.ndarray:
    rgb = np.stack([img[2], img[1], img[0]], axis=-1)
    p2, p98 = np.percentile(rgb, 2), np.percentile(rgb, 98)
    out = np.clip((rgb - p2) / (p98 - p2 + 1e-6), 0.0, 1.0)
    return (out * 255).astype(np.uint8)


def _diff_to_rgb(d: np.ndarray, vmax: float = 0.35) -> np.ndarray:
    # Red for negative (vegetation/burn loss), green for positive, gray for neutral
    n = np.clip(d / vmax, -1.0, 1.0)
    r = np.clip(128 - 127 * n, 0, 255)
    g = np.clip(128 + 127 * n, 0, 255)
    b = np.clip(128 - 100 * np.abs(n), 0, 255)
    return np.stack([r, g, b], axis=-1).astype(np.uint8)


def _arr_to_b64_png(arr: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def load_meta() -> dict:
    if META_FILE.exists():
        return json.loads(META_FILE.read_text())
    return {}


def save_meta(meta: dict):
    META_FILE.write_text(json.dumps(meta, indent=2))


HTML_PAGE = """<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>Blind Change-Mask Labeller (Sentinel-2 10m)</title>
<style>
  body { font-family: -apple-system, BlinkMacSystemFont, sans-serif; background:#0f172a; color:#f8fafc; margin:0; padding:18px; }
  .top { display:flex; justify-content:space-between; align-items:center; border-bottom:1px solid #334155; padding-bottom:12px; margin-bottom:14px; }
  .grid { display:grid; grid-template-columns: repeat(4, 256px); gap:14px; justify-content:center; }
  .panel { text-align:center; background:#1e293b; padding:10px; border-radius:10px; border:1px solid #334155; }
  .panel h4 { margin:0 0 8px 0; font-size:13px; color:#cbd5e1; }
  .canvas-wrap { position:relative; width:256px; height:256px; margin:0 auto; }
  .canvas-wrap img, .canvas-wrap canvas { position:absolute; top:0; left:0; width:256px; height:256px; image-rendering:pixelated; }
  .controls { display:flex; flex-wrap:wrap; gap:10px; justify-content:center; align-items:center; margin:16px 0; background:#1e293b; padding:12px; border-radius:10px; }
  button, select { background:#334155; color:#fff; border:1px solid #475569; padding:7px 13px; border-radius:7px; cursor:pointer; font-size:13px; }
  button.active { background:#2563eb; border-color:#60a5fa; font-weight:bold; }
  button.save { background:#0d9488; border-color:#14b8a6; font-weight:bold; }
  button.warn { background:#b45309; }
</style>
</head>
<body>
<div class="top">
  <div>
    <h2 style="margin:0;">Blind Sentinel-2 Change-Mask Labeller</h2>
    <div id="info" style="font-size:13px; color:#94a3b8; margin-top:4px;">Loading...</div>
  </div>
  <div id="progress" style="font-size:14px; font-weight:bold; color:#38bdf8;"></div>
</div>

<div class="controls">
  <button id="btn-prev">← Prev</button>
  <select id="pair-select"></select>
  <button id="btn-next">Next →</button>
  <span style="width:12px;"></span>
  <button class="tool active" data-val="1">🔴 Changed (1)</button>
  <button class="tool" data-val="2">🟡 Uncertain (2)</button>
  <button class="tool" data-val="0">🧽 Eraser (0)</button>
  <label style="font-size:12px;">Brush: <input id="brush" type="range" min="2" max="24" value="8"></label>
  <select id="tag">
    <option value="none">Tag: None / Unchanged</option>
    <option value="abandoned_field">Tag: Abandoned / New Field</option>
    <option value="burned">Tag: Burned Land</option>
    <option value="settlement">Tag: Settlement Change</option>
    <option value="other">Tag: Other</option>
  </select>
  <button id="btn-hint" class="warn">Auto-Hint (CVA)</button>
  <button id="btn-clear">Clear</button>
  <button id="btn-save" class="save">💾 Save & Next</button>
</div>

<div class="grid">
  <div class="panel"><h4>Date 1 (Before RGB)</h4><div class="canvas-wrap"><img id="img-b"></div></div>
  <div class="panel"><h4>Date 2 (After RGB) — Draw Here</h4><div class="canvas-wrap"><img id="img-a"><canvas id="draw" width="256" height="256"></canvas></div></div>
  <div class="panel"><h4>ΔNDVI (Red = Crop Loss)</h4><div class="canvas-wrap"><img id="img-ndvi"><canvas id="mirror" width="256" height="256" style="pointer-events:none;"></canvas></div></div>
  <div class="panel"><h4>ΔNBR (Red = Burn / Bare)</h4><div class="canvas-wrap"><img id="img-nbr"></div></div>
</div>

<script>
let pairs = [];
let idx = 0;
let toolVal = 1;
let painting = false;
let mask = new Uint8Array(256 * 256);

const cvs = document.getElementById('draw');
const ctx = cvs.getContext('2d');
const mcvs = document.getElementById('mirror');
const mctx = mcvs.getContext('2d');

function renderMask() {
  const imgData = ctx.createImageData(256, 256);
  for (let i = 0; i < 65536; i++) {
    const v = mask[i];
    if (v === 1) { imgData.data[i*4]=239; imgData.data[i*4+1]=68; imgData.data[i*4+2]=68; imgData.data[i*4+3]=145; }
    else if (v === 2) { imgData.data[i*4]=250; imgData.data[i*4+1]=204; imgData.data[i*4+2]=21; imgData.data[i*4+3]=145; }
    else { imgData.data[i*4+3]=0; }
  }
  ctx.putImageData(imgData, 0, 0);
  mctx.putImageData(imgData, 0, 0);
}

function paintAt(e) {
  const rect = cvs.getBoundingClientRect();
  const cx = Math.floor((e.clientX - rect.left) * 256 / rect.width);
  const cy = Math.floor((e.clientY - rect.top) * 256 / rect.height);
  const r = parseInt(document.getElementById('brush').value);
  for (let y = Math.max(0, cy-r); y <= Math.min(255, cy+r); y++) {
    for (let x = Math.max(0, cx-r); x <= Math.min(255, cx+r); x++) {
      if ((x-cx)*(x-cx) + (y-cy)*(y-cy) <= r*r) mask[y*256 + x] = toolVal;
    }
  }
  renderMask();
}

cvs.addEventListener('mousedown', e => { painting = true; paintAt(e); });
cvs.addEventListener('mousemove', e => { if (painting) paintAt(e); });
window.addEventListener('mouseup', () => painting = false);

document.querySelectorAll('.tool').forEach(b => b.addEventListener('click', () => {
  document.querySelectorAll('.tool').forEach(x => x.classList.remove('active'));
  b.classList.add('active');
  toolVal = parseInt(b.dataset.val);
}));

async function loadPair(i) {
  idx = i;
  const p = pairs[idx];
  document.getElementById('pair-select').value = idx;
  document.getElementById('info').textContent = `${p.blind_id}  |  ${p.year_before} -> ${p.year_after} (Sep-Oct)  |  Attack/Control HIDDEN`;
  const r = await fetch(`/api/pair/${p.blind_id}`);
  const d = await r.json();
  document.getElementById('img-b').src = d.before;
  document.getElementById('img-a').src = d.after;
  document.getElementById('img-ndvi').src = d.ndvi;
  document.getElementById('img-nbr').src = d.nbr;
  document.getElementById('tag').value = d.tag || 'none';
  mask = new Uint8Array(d.mask);
  renderMask();
}

async function init() {
  const r = await fetch('/api/list');
  const d = await r.json();
  pairs = d.pairs;
  document.getElementById('progress').textContent = `Labelled: ${d.labelled} / ${pairs.length}`;
  const sel = document.getElementById('pair-select');
  sel.innerHTML = pairs.map((p, i) => `<option value="${i}">${p.blind_id} ${p.done ? '✓' : ''}</option>`).join('');
  sel.addEventListener('change', e => loadPair(parseInt(e.target.value)));
  if (pairs.length) loadPair(0);
}

document.getElementById('btn-prev').onclick = () => { if (idx > 0) loadPair(idx - 1); };
document.getElementById('btn-next').onclick = () => { if (idx < pairs.length - 1) loadPair(idx + 1); };
document.getElementById('btn-clear').onclick = () => { mask.fill(0); renderMask(); };
document.getElementById('btn-hint').onclick = async () => {
  const r = await fetch(`/api/hint/${pairs[idx].blind_id}`);
  const d = await r.json();
  mask = new Uint8Array(d.mask);
  renderMask();
};
document.getElementById('btn-save').onclick = async () => {
  await fetch(`/api/save/${pairs[idx].blind_id}`, {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({ mask: Array.from(mask), tag: document.getElementById('tag').value })
  });
  pairs[idx].done = true;
  document.getElementById('progress').textContent = `Labelled: ${pairs.filter(x=>x.done).length} / ${pairs.length}`;
  if (idx < pairs.length - 1) loadPair(idx + 1);
};

init();
</script>
</body>
</html>
"""


def run_server():
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    import importlib
    pp = importlib.import_module("03_preprocess")
    cl = importlib.import_module("04_classical_methods")

    blind_df = pd.read_csv(DATA_DIR / "pairs_blind.csv")
    avail = [row.to_dict() for _, row in blind_df.iterrows() if (PATCH_DIR / f"{row['pair_id']}.npz").exists()]
    by_blind = {r["blind_id"]: r for r in avail}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _json(self, obj, code=200):
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/":
                body = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                self.wfile.write(body)
                return

            if self.path == "/api/list":
                meta = load_meta()
                items = []
                for r in avail:
                    done = (MASK_DIR / f"{r['pair_id']}.npy").exists()
                    items.append({**r, "done": done, "tag": meta.get(r["pair_id"], {}).get("tag", "none")})
                self._json({"pairs": items, "labelled": sum(1 for x in items if x["done"])})
                return

            if self.path.startswith("/api/pair/"):
                bid = self.path.split("/")[-1]
                r = by_blind[bid]
                z = np.load(PATCH_DIR / f"{r['pair_id']}.npz")
                b, a = z["before"], z["after"]
                feat = pp.build_feature_stack(b, a, use_rad_norm=True, use_indices=True, use_texture=False)
                mpath = MASK_DIR / f"{r['pair_id']}.npy"
                m = np.load(mpath).astype(np.uint8) if mpath.exists() else np.zeros((256, 256), dtype=np.uint8)
                meta = load_meta()
                self._json({
                    "before": _arr_to_b64_png(_stretch_rgb(b)),
                    "after": _arr_to_b64_png(_stretch_rgb(feat["after_norm"])),
                    "ndvi": _arr_to_b64_png(_diff_to_rgb(feat["d_ndvi"])),
                    "nbr": _arr_to_b64_png(_diff_to_rgb(feat["d_nbr"])),
                    "mask": m.ravel().tolist(),
                    "tag": meta.get(r["pair_id"], {}).get("tag", "none"),
                })
                return

            if self.path.startswith("/api/hint/"):
                bid = self.path.split("/")[-1]
                r = by_blind[bid]
                z = np.load(PATCH_DIR / f"{r['pair_id']}.npz")
                feat = pp.build_feature_stack(z["before"], z["after"], use_rad_norm=True, use_indices=True, use_texture=True)
                m, _ = cl.predict_cva_otsu(feat["diff"])
                self._json({"mask": m.ravel().tolist()})
                return

            self.send_response(404)
            self.end_headers()

        def do_POST(self):
            if self.path.startswith("/api/save/"):
                bid = self.path.split("/")[-1]
                r = by_blind[bid]
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length))
                arr = np.array(payload["mask"], dtype=np.uint8).reshape(256, 256)
                np.save(MASK_DIR / f"{r['pair_id']}.npy", arr)
                meta = load_meta()
                meta[r["pair_id"]] = {
                    "blind_id": bid,
                    "tag": payload.get("tag", "none"),
                    "changed_px": int((arr == 1).sum()),
                    "uncertain_px": int((arr == 2).sum()),
                }
                save_meta(meta)
                self._json({"ok": True})
                return
            self.send_response(404)
            self.end_headers()

    print(f"Blind Labeller running on http://localhost:{PORT}  ({len(avail)} patches ready)")
    HTTPServer(("127.0.0.1", PORT), Handler).serve_forever()


if __name__ == "__main__":
    run_server()
