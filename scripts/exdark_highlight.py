"""Real-scene highlight metrics on ExDark test (2,563 images), never used for training.

Preprocessing matches member E's pipeline (scripts/exdark_prep.py + exdark_enhance.py):
cv2.imread -> long side <= 640 with INTER_AREA -> RGB 0..1 -> reflect-pad to even ->
model -> clamp -> uint8. Metrics are computed on the uint8 output, like slide_gap_a.py.

Per image we store raw counts/sums, so pooled numbers and paired bootstraps can be
recomputed later without re-running the network:
  clip_in_T / clip_out_T     pixels with maxRGB >= T (T = 0.90, 0.95, 0.98)
  bright                     input luma >= 0.3 and input maxRGB < 0.98 (lit, detail still there)
  newly_T                    bright pixels whose output maxRGB >= T
  bright_yin / bright_yout   luma sums over bright pixels (output/input brightness ratio)
  bright_std_in / _out       luma std inside the bright region (contrast kept?)
  dark / dark_yin / dark_yout input luma < 0.1: is the dark part still brightened?
  y_out                      mean output luma

  python scripts/exdark_highlight.py --weights ckpt.pth --tag hl_s100_it10000 \
      --img_root /kaggle/input/exdark-dataset --out results/exdark_hl
"""
import argparse
import csv
import hashlib
import json
import os
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from eval_lol import REPO, build_model  # noqa: E402

ROOT = os.path.dirname(HERE)
THRS = (0.90, 0.95, 0.98)
BRIGHT, DARK = 0.30, 0.10
HIGHLIGHT = 0.60          # stricter "real highlight" mask added after the v1 run (0.30 also counts white objects)
W = np.array([0.2126, 0.7152, 0.0722], np.float32)


def prep(path, long_side=640):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    h, w = img.shape[:2]
    s = long_side / max(h, w)
    return cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA) if s < 1 else img


def stats(a, b):
    """a, b: HWC float RGB in 0..1 (input, output)."""
    ya, yb = a @ W, b @ W
    ma, mb = a.max(-1), b.max(-1)
    bright = (ya >= BRIGHT) & (ma < 0.98)
    dark = ya < DARK
    r = {"n": int(ya.size), "bright": int(bright.sum()), "dark": int(dark.sum()), "y_out": float(yb.mean())}
    for t in THRS:
        k = f"{t:.2f}"
        r[f"clip_in_{k}"] = int((ma >= t).sum())
        r[f"clip_out_{k}"] = int((mb >= t).sum())
        r[f"newly_{k}"] = int((bright & (mb >= t)).sum())
    r["bright_yin"] = float(ya[bright].sum())
    r["bright_yout"] = float(yb[bright].sum())
    r["bright_std_in"] = float(ya[bright].std()) if r["bright"] > 1 else 0.0
    r["bright_std_out"] = float(yb[bright].std()) if r["bright"] > 1 else 0.0
    hi = (ya >= HIGHLIGHT) & (ma < 0.98)          # real highlights only: lamps, windows, reflections
    r["hi"] = int(hi.sum())
    r["hi_newly_0.98"] = int((hi & (mb >= 0.98)).sum())
    r["y_out_p01"] = float(np.quantile(yb, 0.01))   # black level: a lifted value means a grey, hazy look
    r["y_out_std"] = float(yb.std())                # global contrast of the output
    r["dark_yin"] = float(ya[dark].sum())
    r["dark_yout"] = float(yb[dark].sum())
    return r


def pooled(rows):
    s = {k: sum(r[k] for r in rows) for k in rows[0] if k not in ("stem",)}
    out = {"images": len(rows)}
    for t in THRS:
        k = f"{t:.2f}"
        out[f"clipped_in_{k}"] = s[f"clip_in_{k}"] / s["n"]
        out[f"clipped_out_{k}"] = s[f"clip_out_{k}"] / s["n"]
        out[f"bright_newly_clipped_{k}"] = s[f"newly_{k}"] / max(s["bright"], 1)
    out["bright_share"] = s["bright"] / s["n"]
    out["bright_gain"] = s["bright_yout"] / max(s["bright_yin"], 1e-9)
    big = [r for r in rows if r["bright"] >= 0.01 * r["n"] and r["bright_std_in"] > 0]
    out["bright_contrast_kept_median"] = float(np.median([r["bright_std_out"] / r["bright_std_in"] for r in big])) if big else None
    out["bright_newly_clipped_0.98_median_img"] = float(np.median([r["newly_0.98"] / r["bright"] for r in big])) if big else None
    out["highlight_share"] = s["hi"] / s["n"]
    out["highlight_newly_clipped_0.98"] = s["hi_newly_0.98"] / max(s["hi"], 1)
    out["y_out_p01_mean"] = s["y_out_p01"] / len(rows)
    out["y_out_std_mean"] = s["y_out_std"] / len(rows)
    out["dark_y_in"] = s["dark_yin"] / max(s["dark"], 1)
    out["dark_y_out"] = s["dark_yout"] / max(s["dark"], 1)
    out["y_out_mean_img"] = s["y_out"] / len(rows)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--img_root", required=True, help="folder holding the ExDark class folders")
    ap.add_argument("--files", default=os.path.join(ROOT, "lists/exdark_test_files.txt"))
    ap.add_argument("--md5", default=os.path.join(ROOT, "lists/exdark_resize_md5.txt"))
    ap.add_argument("--opt", default=os.path.join(REPO, "Options/Multinex_LOL-v1.yaml"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    files = [ln.strip() for ln in open(args.files) if ln.strip()]
    if args.limit:
        files = files[:args.limit]
    want = dict(ln.split() for ln in open(args.md5) if ln.strip())
    model = build_model(args.opt, args.weights, args.device)
    rows, t0, md5_ok, md5_n = [], time.time(), 0, 0
    with torch.inference_mode():
        for rel in files:
            stem = os.path.splitext(os.path.basename(rel))[0]
            bgr = prep(os.path.join(args.img_root, rel))
            if stem in want:
                md5_n += 1
                md5_ok += hashlib.md5(bgr.tobytes()).hexdigest() == want[stem]
            a = np.ascontiguousarray(bgr[:, :, ::-1])
            x = torch.from_numpy(a).float().div(255).permute(2, 0, 1)[None].to(args.device)
            h, w = x.shape[2:]
            x = F.pad(x, (0, w % 2, 0, h % 2), "reflect")
            y = torch.clamp(model(x)[:, :, :h, :w], 0, 1)
            b = ((y[0].permute(1, 2, 0).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)).astype(np.float32) / 255
            rows.append({"stem": stem, **stats(a.astype(np.float32) / 255, b)})
    os.makedirs(args.out, exist_ok=True)
    summ = {"tag": args.tag, "weights": args.weights, "sec": round(time.time() - t0, 1),
            "resize_md5_match": f"{md5_ok}/{md5_n}", **pooled(rows)}
    with open(os.path.join(args.out, f"{args.tag}.json"), "w") as f:
        json.dump(summ, f, indent=2)
    with open(os.path.join(args.out, f"{args.tag}_per_image.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print(json.dumps(summ), flush=True)


if __name__ == "__main__":
    main()
