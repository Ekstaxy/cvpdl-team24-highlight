"""How does a Multinex checkpoint treat regions that are already bright? (member E)

Three probes built only from LOL-v1 images, CPU-friendly:

  1. pixels   real LOL low-light inputs: bin pixels by input luminance and
              compare what the model adds with what the ground truth adds.
  2. sweep    feed the normal-light image scaled by s (0.05 .. 1.0): does the
              output brightness follow the input (fixed gain) or stay put
              (adapts to exposure)?
  3. patch    paste a well-lit crop (from the ground truth, times m) into the
              real dark input: is the lit region left alone or pushed to white,
              and does it change how the dark surroundings are enhanced?

  python scripts/probe_highlight.py --weights multinex/pretrained_weights/Multinex_LOL-v1.pth --tag official
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_lol import REPO, build_model, list_images, mx_utils  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAT = 0.98  # a pixel counts as "blown" when its largest channel reaches this
BINS = [0.0, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 1.0001]
SCALES = [0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.70, 1.00]
PATCH_GAINS = [0.5, 1.0, 1.5]


def luma(a):
    return 0.2126 * a[..., 0] + 0.7152 * a[..., 1] + 0.0722 * a[..., 2]


def load(p):
    return np.float32(mx_utils.load_img(p)) / 255.0


def run(model, img):
    """HWC float RGB in 0..1 -> (unclamped output, clamped output)."""
    x = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1)[None]
    h, w = x.shape[2:]
    x = F.pad(x, (0, w % 2, 0, h % 2), "reflect")
    dev = next(model.parameters()).device
    y = model(x.to(dev))[0, :, :h, :w].permute(1, 2, 0).cpu().numpy()
    return y, np.clip(y, 0, 1)


def blown(a):
    return float((a.max(-1) >= SAT).mean())


def probe_pixels(model, pairs):
    acc = {k: np.zeros(len(BINS) - 1) for k in ("n", "in", "out", "gt", "out_blown", "gt_blown")}
    for ip, tp in pairs:
        img, gt = load(ip), load(tp)
        _, out = run(model, img)
        li, lo, lg = luma(img), luma(out), luma(gt)
        idx = np.digitize(li, BINS) - 1
        for b in range(len(BINS) - 1):
            m = idx == b
            acc["n"][b] += m.sum()
            acc["in"][b] += li[m].sum()
            acc["out"][b] += lo[m].sum()
            acc["gt"][b] += lg[m].sum()
            acc["out_blown"][b] += (out.max(-1)[m] >= SAT).sum()
            acc["gt_blown"][b] += (gt.max(-1)[m] >= SAT).sum()
    rows = []
    total = acc["n"].sum()
    for b in range(len(BINS) - 1):
        n = acc["n"][b]
        if n == 0:
            continue
        rows.append({"bin": f"{BINS[b]:.2f}-{min(BINS[b + 1], 1.0):.2f}", "share_of_pixels": n / total,
                     "in": acc["in"][b] / n, "out": acc["out"][b] / n, "gt": acc["gt"][b] / n,
                     "model_adds": (acc["out"][b] - acc["in"][b]) / n, "gt_adds": (acc["gt"][b] - acc["in"][b]) / n,
                     "out_blown": acc["out_blown"][b] / n, "gt_blown": acc["gt_blown"][b] / n})
    return rows


def probe_sweep(model, pairs):
    rows = []
    for s in SCALES:
        r = {"scale": s, "in": [], "out": [], "out_blown": [], "in_blown": [], "over_one": []}
        for _, tp in pairs:
            x = load(tp) * s
            raw, out = run(model, x)
            r["in"].append(luma(x).mean())
            r["out"].append(luma(out).mean())
            r["in_blown"].append(blown(x))
            r["out_blown"].append(blown(out))
            r["over_one"].append(float((raw.max(-1) > 1.0).mean()))
        rows.append({k: (float(np.mean(v)) if isinstance(v, list) else v) for k, v in r.items()})
        rows[-1]["gain"] = rows[-1]["out"] / rows[-1]["in"]
    return rows


def probe_patch(model, pairs, save_dir, frac=0.4, gains=PATCH_GAINS):
    """Centre patch (frac of each side) replaced by the ground-truth crop times m."""
    rows, examples = [], []
    lo, hi = 0.5 - frac / 2, 0.5 + frac / 2
    for m in gains:
        r = {k: [] for k in ("patch_in", "patch_out", "patch_in_blown", "patch_out_blown", "patch_in_std",
                             "patch_out_std", "patch_mae", "bg_in", "bg_out", "bg_out_nopatch")}
        for i, (ip, tp) in enumerate(pairs):
            img, gt = load(ip), load(tp)
            h, w = img.shape[:2]
            y0, y1, x0, x1 = int(h * lo), int(h * hi), int(w * lo), int(w * hi)
            patch = np.clip(gt[y0:y1, x0:x1] * m, 0, 1)
            x = img.copy()
            x[y0:y1, x0:x1] = patch
            _, out = run(model, x)
            _, ref = run(model, img)
            e = 8  # ignore a thin frame so the hard edge does not dominate
            pin, pout = patch[e:-e, e:-e], out[y0 + e:y1 - e, x0 + e:x1 - e]
            bg = np.ones((h, w), bool)
            bg[y0 - e:y1 + e, x0 - e:x1 + e] = False
            r["patch_in"].append(luma(pin).mean())
            r["patch_out"].append(luma(pout).mean())
            r["patch_in_blown"].append(blown(pin))
            r["patch_out_blown"].append(blown(pout))
            r["patch_in_std"].append(luma(pin).std())
            r["patch_out_std"].append(luma(pout).std())
            r["patch_mae"].append(float(np.abs(pout - pin).mean()))
            r["bg_in"].append(luma(img)[bg].mean())
            r["bg_out"].append(luma(out)[bg].mean())
            r["bg_out_nopatch"].append(luma(ref)[bg].mean())
            if save_dir and m == 1.0 and i < 4:
                examples.append(np.concatenate([x, out, ref], axis=1))
        row = {"patch_gain": m, "patch_side_frac": frac, "patch_area_frac": frac * frac}
        row.update({k: float(np.mean(v)) for k, v in r.items()})
        rows.append(row)
    if examples:
        import cv2
        grid = (np.concatenate(examples, axis=0) * 255 + 0.5).astype(np.uint8)
        cv2.imwrite(os.path.join(save_dir, "patch_examples.jpg"), grid[:, :, ::-1])
    return rows


def plot(res, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    p = res["pixels_test"]
    xs = [r["in"] for r in p]
    ax[0].plot(xs, [r["model_adds"] for r in p], "o-", label="model adds")
    ax[0].plot(xs, [r["gt_adds"] for r in p], "s--", label="ground truth adds")
    ax[0].set(xlabel="input luminance (real LOL low-light pixels)", ylabel="added luminance",
              title="1. What is added, by input brightness")
    ax[0].legend()
    s = res["sweep"]
    ax[1].plot([r["in"] for r in s], [r["out"] for r in s], "o-", label="model output")
    ax[1].plot([0, 0.5], [0, 0.5], ":", color="gray", label="output = input")
    ax[1].set(xlabel="mean input luminance (GT x scale)", ylabel="mean output luminance",
              title="2. Exposure sweep")
    ax[1].legend()
    ax2 = ax[1].twinx()
    ax2.plot([r["in"] for r in s], [100 * r["out_blown"] for r in s], "^-", color="tab:red")
    ax2.set_ylabel("blown pixels in output (%)", color="tab:red")
    q = res["patch"]
    w, xx = 0.35, np.arange(len(q))
    ax[2].bar(xx - w / 2, [r["patch_in"] for r in q], w, label="lit patch, input")
    ax[2].bar(xx + w / 2, [r["patch_out"] for r in q], w, label="lit patch, output")
    ax[2].set_xticks(xx, [f"GT x {r['patch_gain']}" for r in q])
    ax[2].set(ylabel="mean luminance inside patch", title="3. Well-lit patch inside a dark image")
    ax[2].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--opt", default=os.path.join(REPO, "Options/Multinex_LOL-v1.yaml"))
    ap.add_argument("--weights", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--data", default=os.path.join(REPO, "data/LOLv1"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results/lolv1/highlight_probe"))
    ap.add_argument("--train_every", type=int, default=8, help="use every n-th training pair for probe 1")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    out_dir = os.path.join(args.out, args.tag)
    os.makedirs(out_dir, exist_ok=True)
    model = build_model(args.opt, args.weights, args.device)

    def pairs(split):
        a, b = list_images(f"{args.data}/{split}/input"), list_images(f"{args.data}/{split}/target")
        assert [os.path.basename(p) for p in a] == [os.path.basename(p) for p in b] and a
        return list(zip(a, b))

    test, train = pairs("Test"), pairs("Train")[::args.train_every]
    res = {"tag": args.tag, "weights": os.path.relpath(args.weights), "n_test": len(test), "n_train_sample": len(train),
           "blown_threshold": SAT}
    with torch.inference_mode():
        res["pixels_test"] = probe_pixels(model, test)
        print("probe 1 (test) done", flush=True)
        res["pixels_train_sample"] = probe_pixels(model, train)
        print("probe 1 (train sample) done", flush=True)
        res["sweep"] = probe_sweep(model, test)
        print("probe 2 done", flush=True)
        res["patch"] = probe_patch(model, test, out_dir)
        res["patch_sizes"] = [probe_patch(model, test, None, frac=fr, gains=[1.0])[0] for fr in (0.1, 0.2)]
        res["patch_sizes"].append(next(r for r in res["patch"] if r["patch_gain"] == 1.0))
        print("probe 3 done", flush=True)
    with open(os.path.join(out_dir, "probe.json"), "w") as f:
        json.dump(res, f, indent=2)
    plot(res, os.path.join(out_dir, "probe.png"))

    for name in ("pixels_test", "pixels_train_sample"):
        print(f"\n[{name}] bin  share   in    out   gt   model_adds gt_adds  out_blown gt_blown")
        for r in res[name]:
            print(f"  {r['bin']}  {100 * r['share_of_pixels']:6.2f}%  {r['in']:.3f} {r['out']:.3f} {r['gt']:.3f}  "
                  f"{r['model_adds']:+.3f}   {r['gt_adds']:+.3f}   {100 * r['out_blown']:5.1f}%  {100 * r['gt_blown']:5.1f}%")
    print("\n[sweep] scale  in    out   gain  in_blown out_blown raw>1")
    for r in res["sweep"]:
        print(f"  {r['scale']:.2f}  {r['in']:.3f} {r['out']:.3f} {r['gain']:5.2f}  {100 * r['in_blown']:5.1f}%  "
              f"{100 * r['out_blown']:5.1f}%  {100 * r['over_one']:5.1f}%")
    print("\n[patch] gain  patch in->out   blown in->out   std in->out   MAE    bg in -> out (no patch)")
    for r in res["patch"] + res["patch_sizes"][:2]:
        print(f"  x{r['patch_gain']} area {100 * r['patch_area_frac']:4.1f}%  {r['patch_in']:.3f}->{r['patch_out']:.3f}  "
              f"{100 * r['patch_in_blown']:5.1f}%->{100 * r['patch_out_blown']:5.1f}%  "
              f"{r['patch_in_std']:.3f}->{r['patch_out_std']:.3f}  {r['patch_mae']:.3f}  "
              f"{r['bg_in']:.3f} -> {r['bg_out']:.3f} ({r['bg_out_nopatch']:.3f})")


if __name__ == "__main__":
    main()
