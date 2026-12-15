"""Team 24 unified LOL evaluation (member E).

Device-agnostic re-implementation of the paired branch of the official
`multinex/Enhancement/test.py` (which hard-codes .cuda()). The model, the
padding, the clamping and the PSNR / SSIM / LPIPS functions are the official
ones, imported from the cloned repo, so numbers are directly comparable with
the paper. Any Multinex-Standard checkpoint (official, A's fine-tune, the
same-budget control) can be scored by changing --weights only.

Example (CPU):
  python scripts/eval_lol.py --weights multinex/pretrained_weights/Multinex_LOL-v1.pth \
      --tag official --out results/lolv1
"""
import argparse
import csv
import json
import os
import sys
import time
from glob import glob

import numpy as np
import torch
import torch.nn.functional as F
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(os.path.dirname(HERE), "multinex")
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "Enhancement"))

import utils as mx_utils  # noqa: E402  (multinex/Enhancement/utils.py)
from basicsr.models.archs import define_network  # noqa: E402
from natsort import natsorted  # noqa: E402
from skimage import img_as_ubyte  # noqa: E402


def build_model(opt_path, weights, device):
    with open(opt_path, "r", encoding="utf-8") as f:
        net_opt = yaml.safe_load(f)["network_g"]
    model = define_network(dict(net_opt))
    ckpt = torch.load(weights, map_location="cpu")
    state = ckpt["params"] if "params" in ckpt else ckpt
    state = {k[len("module."):] if k.startswith("module.") else k: v for k, v in state.items()}
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def list_images(d):
    return natsorted(glob(os.path.join(d, "*.png")) + glob(os.path.join(d, "*.jpg")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--opt", default=os.path.join(REPO, "Options/Multinex_LOL-v1.yaml"))
    ap.add_argument("--weights", required=True)
    ap.add_argument("--input_dir", default=os.path.join(REPO, "data/LOLv1/Test/input"))
    ap.add_argument("--target_dir", default=os.path.join(REPO, "data/LOLv1/Test/target"))
    ap.add_argument("--tag", required=True, help="row name in the summary table")
    ap.add_argument("--out", default="results/lolv1")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--no_save", action="store_true")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    device = torch.device(args.device)

    import lpips
    lpips_fn = lpips.LPIPS(net="alex", verbose=False).to(device).eval()

    model = build_model(args.opt, args.weights, device)
    n_params = sum(p.numel() for p in model.parameters())

    inputs, targets = list_images(args.input_dir), list_images(args.target_dir)
    assert len(inputs) == len(targets) > 0, (len(inputs), len(targets))
    assert [os.path.basename(p) for p in inputs] == [os.path.basename(p) for p in targets]

    img_dir = os.path.join(args.out, args.tag)
    os.makedirs(img_dir, exist_ok=True)

    rows, factor, t_infer = [], 2, 0.0
    with torch.inference_mode():
        for ip, tp in zip(inputs, targets):
            img = np.float32(mx_utils.load_img(ip)) / 255.0
            tgt = np.float32(mx_utils.load_img(tp)) / 255.0
            x = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).to(device)
            _, _, h, w = x.shape
            H, W = ((h + factor) // factor) * factor, ((w + factor) // factor) * factor
            padh = H - h if h % factor != 0 else 0
            padw = W - w if w % factor != 0 else 0
            x = F.pad(x, (0, padw, 0, padh), "reflect")

            t0 = time.perf_counter()
            y = model(x)
            t_infer += time.perf_counter() - t0

            y = torch.clamp(y[:, :, :h, :w], 0, 1).cpu().permute(0, 2, 3, 1).squeeze(0).numpy()

            def lp(a):
                return torch.from_numpy(a.astype(np.float32)).permute(2, 0, 1).unsqueeze(0).to(device) * 2 - 1

            rows.append({
                "image": os.path.basename(ip),
                "psnr": float(mx_utils.PSNR(y, tgt, False)),
                "ssim": float(mx_utils.calculate_ssim(y, tgt, border=0, gtmean=False)),
                "psnr_gtmean": float(mx_utils.PSNR(y, tgt, True)),
                "ssim_gtmean": float(mx_utils.calculate_ssim(y, tgt, border=0, gtmean=True)),
                "lpips": float(lpips_fn(lp(y), lp(tgt)).item()),
                "in_mean": float(img.mean()),
                "out_mean": float(y.mean()),
                "gt_mean": float(tgt.mean()),
            })
            if not args.no_save:
                mx_utils.save_img(os.path.join(img_dir, os.path.splitext(os.path.basename(ip))[0] + ".png"),
                                  img_as_ubyte(y))

    keys = [k for k in rows[0] if k != "image"]
    summary = {k: float(np.mean([r[k] for r in rows])) for k in keys}
    summary.update(tag=args.tag, weights=os.path.relpath(args.weights), n_images=len(rows),
                   n_params=n_params, device=str(device), sec_per_image=t_infer / len(rows))

    with open(os.path.join(args.out, f"{args.tag}_per_image.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    with open(os.path.join(args.out, f"{args.tag}_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"[{args.tag}] images={len(rows)} params={n_params} device={device} "
          f"{summary['sec_per_image']*1000:.0f} ms/img")
    print(f"  PSNR {summary['psnr']:.4f}  SSIM {summary['ssim']:.4f}  LPIPS {summary['lpips']:.4f}")
    print(f"  GT-mean: PSNR {summary['psnr_gtmean']:.4f}  SSIM {summary['ssim_gtmean']:.4f}")


if __name__ == "__main__":
    main()
