"""Blind mask labeling tool for change detection.

Usage:
    python src/label.py              # start from the first unlabeled pair
    python src/label.py BLIND_005    # jump to a specific blind id

Controls (on the right panel only):
    LEFT CLICK  / DRAG : paint change (red)
    RIGHT CLICK / DRAG : paint no-change (erase)
    MIDDLE CLICK/ DRAG : paint uncertain (yellow)
    [ or -             : smaller brush
    ] or =             : larger brush
    s                  : save current mask and go to next
    n or SPACE         : next without saving
    p                  : previous
    c                  : clear the current mask
    q or ESC           : quit

Masks are saved as 8-bit PNGs in masks/{BLIND_ID}.png
with pixel values 0 (no change), 1 (change), 2 (uncertain).
"""
from pathlib import Path
import sys

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MASKS_DIR = ROOT / "masks"
MASKS_DIR.mkdir(exist_ok=True)

PATCH_SIZE = 256
PANEL_SIZE = 512
WINDOW = "labeler"

COLOR_CHANGE = (0, 0, 255)
COLOR_UNCERTAIN = (0, 200, 200)


def load_patch(pair_id):
    d = np.load(DATA_DIR / "patches" / f"{pair_id}.npz")
    return d["before"], d["after"]


def to_rgb_bgr(bands, gain=3.0):
    rgb = np.stack([bands[2], bands[1], bands[0]], axis=-1)
    rgb = np.clip(rgb * gain, 0, 1)
    return cv2.cvtColor((rgb * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)


def render(before_img, after_img, mask, brush, blind_id, info):
    over = after_img.copy()
    over[mask == 1] = COLOR_CHANGE
    over[mask == 2] = COLOR_UNCERTAIN
    blended = cv2.addWeighted(after_img, 0.5, over, 0.5, 0)

    disp_before = cv2.resize(before_img, (PANEL_SIZE, PANEL_SIZE), interpolation=cv2.INTER_NEAREST)
    disp_after = cv2.resize(blended, (PANEL_SIZE, PANEL_SIZE), interpolation=cv2.INTER_NEAREST)

    canvas = np.zeros((PANEL_SIZE + 60, PANEL_SIZE * 2 + 10, 3), dtype=np.uint8)
    canvas[:PANEL_SIZE, :PANEL_SIZE] = disp_before
    canvas[:PANEL_SIZE, PANEL_SIZE + 10:PANEL_SIZE * 2 + 10] = disp_after
    cv2.putText(canvas, "BEFORE", (10, PANEL_SIZE + 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(canvas, f"AFTER  {blind_id}  brush={brush}  {info}",
                (PANEL_SIZE + 20, PANEL_SIZE + 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(canvas, "L=change  R=erase  M=uncertain  s=save  n=next  p=prev  c=clear  q=quit",
                (10, PANEL_SIZE + 55),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
    return canvas


class Labeler:
    def __init__(self, blind_df):
        self.df = blind_df
        self.i = 0
        self.brush = 6
        self.drawing_value = 0
        self.drawing = False
        self.load_current()

    def load_current(self):
        row = self.df.iloc[self.i]
        self.blind_id = row["blind_id"]
        self.pair_id = row["pair_id"]
        before, after = load_patch(self.pair_id)
        self.before_img = to_rgb_bgr(before)
        self.after_img = to_rgb_bgr(after)
        path = MASKS_DIR / f"{self.blind_id}.png"
        if path.exists():
            self.mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        else:
            self.mask = np.zeros((PATCH_SIZE, PATCH_SIZE), dtype=np.uint8)

    def save(self):
        out = MASKS_DIR / f"{self.blind_id}.png"
        cv2.imwrite(str(out), self.mask)
        return out

    def on_mouse(self, event, x, y, flags, param):
        if x < PANEL_SIZE + 10:
            return
        rx = x - (PANEL_SIZE + 10)
        if not (0 <= rx < PANEL_SIZE and 0 <= y < PANEL_SIZE):
            return
        mx = rx * PATCH_SIZE // PANEL_SIZE
        my = y * PATCH_SIZE // PANEL_SIZE

        if event == cv2.EVENT_LBUTTONDOWN:
            self.drawing = True
            self.drawing_value = 1
        elif event == cv2.EVENT_RBUTTONDOWN:
            self.drawing = True
            self.drawing_value = 0
        elif event == cv2.EVENT_MBUTTONDOWN:
            self.drawing = True
            self.drawing_value = 2
        elif event in (cv2.EVENT_LBUTTONUP, cv2.EVENT_RBUTTONUP, cv2.EVENT_MBUTTONUP):
            self.drawing = False

        if self.drawing:
            cv2.circle(self.mask, (mx, my), self.brush, int(self.drawing_value), -1)


def resolve_start(blind_df, arg):
    if arg:
        hits = blind_df.index[blind_df["blind_id"] == arg].tolist()
        if hits:
            return int(hits[0])
        print(f"warning: {arg} not found, starting at 0")
    return 0


def main():
    blind = pd.read_csv(DATA_DIR / "pairs_blind.csv")
    available = {p.stem for p in (DATA_DIR / "patches").glob("*.npz")}
    blind = blind[blind["pair_id"].isin(available)].reset_index(drop=True)
    if blind.empty:
        print("no patches available to label"); return

    start_arg = sys.argv[1] if len(sys.argv) > 1 else None
    lab = Labeler(blind)
    lab.i = resolve_start(blind, start_arg)
    lab.load_current()

    cv2.namedWindow(WINDOW)
    cv2.setMouseCallback(WINDOW, lab.on_mouse)

    while True:
        done = sum((MASKS_DIR / f"{b}.png").exists() for b in blind["blind_id"])
        info = f"[{lab.i + 1}/{len(blind)}  done={done}]"
        cv2.imshow(WINDOW, render(lab.before_img, lab.after_img, lab.mask,
                                  lab.brush, lab.blind_id, info))
        k = cv2.waitKey(20) & 0xff
        if k in (ord('q'), 27):
            break
        elif k == ord('s'):
            print(f"saved {lab.save()}")
            lab.i = min(lab.i + 1, len(blind) - 1)
            lab.load_current()
        elif k in (ord('n'), ord(' ')):
            lab.i = min(lab.i + 1, len(blind) - 1)
            lab.load_current()
        elif k == ord('p'):
            lab.i = max(lab.i - 1, 0)
            lab.load_current()
        elif k == ord('c'):
            lab.mask[:] = 0
        elif k in (ord('='), ord(']')):
            lab.brush = min(lab.brush + 2, 40)
        elif k in (ord('-'), ord('[')):
            lab.brush = max(lab.brush - 2, 1)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
