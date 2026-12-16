"""Side-by-side outputs of official / control / aug / hl on a few ExDark test images (+ one LOL image with GT).

Image choice is fixed in advance, not picked by result: ExDark test images whose input has >= 5% "bright"
pixels (luma >= 0.3, not already clipped), 6 drawn with a seeded RNG; plus LOL eval15 image 1.png.

  python tools/show_examples.py --run results/kaggle_a/full_<stamp> --exdark_root <ExDark dir> --device cuda
"""
import argparse
import csv
import os
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from eval_lol import REPO, build_model  # noqa: E402
from exdark_highlight import prep, stats  # noqa: E402

ARMS = ["official", "control", "aug", "hl"]
FONT = None
for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"):
    if os.path.exists(p):
        FONT = p
        break


def font(sz):
    return ImageFont.truetype(FONT, sz) if FONT else ImageFont.load_default()


def run(model, rgb_u8, dev):
    x = torch.from_numpy(rgb_u8).float().div(255).permute(2, 0, 1)[None].to(dev)
    h, w = x.shape[2:]
    x = F.pad(x, (0, w % 2, 0, h % 2), "reflect")
    with torch.inference_mode():
        y = torch.clamp(model(x)[:, :, :h, :w], 0, 1)
    return (y[0].permute(1, 2, 0).cpu().numpy() * 255 + 0.5).astype(np.uint8)


def zoom_box(rgb_u8, size):
    """Square around the brightest part of the input (mean position of its top 0.5% luma pixels)."""
    y = rgb_u8.astype(np.float32) @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    thr = np.quantile(y, 0.995)
    ys, xs = np.nonzero(y >= thr)
    cy, cx = int(ys.mean()), int(xs.mean())
    h, w = y.shape
    s = min(size, h, w)
    y0, x0 = min(max(0, cy - s // 2), h - s), min(max(0, cx - s // 2), w - s)
    return x0, y0, s


def sheet(title, panels, box, note):
    """panels: list of (label, sublabel, rgb_u8). Row 1 full images, row 2 zoom of box, upscaled."""
    x0, y0, s = box
    H, W = panels[0][2].shape[:2]
    cw = 300
    ch = round(H * cw / W)
    zs = cw
    pad, top, lab = 8, 34, 40
    out = Image.new("RGB", (pad + len(panels) * (cw + pad), top + lab + ch + pad + zs + pad + 22), "white")
    d = ImageDraw.Draw(out)
    d.text((pad, 8), title, fill="#1f1f1f", font=font(16))
    for i, (name, sub, img) in enumerate(panels):
        X = pad + i * (cw + pad)
        d.text((X, top), name, fill="#1f1f1f", font=font(14))
        d.text((X, top + 18), sub, fill="#6b6b6b", font=font(12))
        full = Image.fromarray(img).resize((cw, ch), Image.LANCZOS)
        out.paste(full, (X, top + lab))
        r = cw / W
        d.rectangle([X + x0 * r, top + lab + y0 * r, X + (x0 + s) * r, top + lab + (y0 + s) * r], outline="#ffd400", width=2)
        z = Image.fromarray(img[y0:y0 + s, x0:x0 + s]).resize((zs, zs), Image.NEAREST)
        out.paste(z, (X, top + lab + ch + pad))
    d.text((pad, out.height - 20), note, fill="#6b6b6b", font=font(12))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--exdark_root", required=True)
    ap.add_argument("--lol_root", default=os.path.join(REPO, "data/LOLv1/Test"))
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    run_dir = os.path.abspath(args.run)
    out_dir = os.path.join(run_dir, "examples")
    os.makedirs(out_dir, exist_ok=True)

    opt = os.path.join(REPO, "Options/Multinex_LOL-v1.yaml")
    weights = {"official": os.path.join(REPO, "pretrained_weights/Multinex_LOL-v1.pth")}
    for a in ARMS[1:]:
        weights[a] = os.path.join(run_dir, "out/runs", f"{a}_s100", "final.pth")
    models = {a: build_model(opt, w, args.device) for a, w in weights.items()}

    files = [ln.strip() for ln in open(os.path.join(ROOT, "lists/exdark_test_files.txt")) if ln.strip()]
    by_stem = {os.path.splitext(os.path.basename(f))[0]: f for f in files}
    rows = list(csv.DictReader(open(os.path.join(run_dir, "out/eval/exdark/official_per_image.csv"))))
    elig = sorted(r["stem"] for r in rows if int(r["bright"]) >= 0.05 * int(r["n"]))
    pick = list(np.random.default_rng(args.seed).choice(elig, size=args.n, replace=False))
    print(f"{len(elig)} of {len(rows)} ExDark test images have >= 5% bright pixels; picked {pick}")

    made = []
    for stem in pick:
        rel = by_stem[stem]
        a = np.ascontiguousarray(prep(os.path.join(args.exdark_root, rel))[:, :, ::-1])
        panels = [("input", rel, a)]
        for arm in ARMS:
            y = run(models[arm], a, args.device)
            st = stats(a.astype(np.float32) / 255, y.astype(np.float32) / 255)
            nc = st["newly_0.98"] / max(st["bright"], 1)
            panels.append((arm, f"newly clipped {100 * nc:.1f}%  mean Y {y.astype(np.float32).mean() / 255:.2f}", y))
        img = sheet(f"ExDark {rel}", panels, zoom_box(a, 160),
                    "Yellow box = zoom below (brightest part of the input). newly clipped = share of the input's "
                    "bright, unclipped pixels that reach >= 0.98 in the output.")
        p = os.path.join(out_dir, f"exdark_{stem}.png")
        img.save(p)
        made.append(p)

    low = cv2.imread(os.path.join(args.lol_root, "input/1.png"))[:, :, ::-1].copy()
    gt = cv2.imread(os.path.join(args.lol_root, "target/1.png"))[:, :, ::-1].copy()
    panels = [("input", "LOL eval15 1.png", low)]
    for arm in ARMS:
        y = run(models[arm], low, args.device)
        mse = np.mean((y.astype(np.float32) - gt.astype(np.float32)) ** 2)
        panels.append((arm, f"PSNR {10 * np.log10(255 ** 2 / mse):.2f} dB", y))
    panels.append(("ground truth", "", gt))
    img = sheet("LOL-v1 eval15 1.png (has ground truth)", panels, zoom_box(gt, 160),
                "Yellow box = zoom below. PSNR on this single image only.")
    p = os.path.join(out_dir, "lol_1.png")
    img.save(p)
    made.append(p)
    print("\n".join(made))


if __name__ == "__main__":
    main()
