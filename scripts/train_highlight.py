"""Member A's experiment (written by member E): fine-tune Multinex with / without a
highlight-protection term, at the same budget.

Every arm starts from the official Multinex_LOL-v1.pth and sees the same crops,
flips and mixup draws in the same order (a separate RNG drives them), so the arms
differ only in what is listed here:

  control  official HybridLoss (MSE + 0.01 VGG + 0.2 MS-SSIM), official data
  aug      control + "paste a well-lit region" augmentation (after mixup): with
           prob p an irregular soft blob of the ground truth (times gain
           m in [0.6, 1.3]) replaces the same blob of the dark input, and the
           target there is that lit content itself (lit content is left alone)
  hl       aug + highlight-protection term:
             lam * [ L1(out, tgt) on the pasted blob R
                     + beta * mean relu(maxRGB(out) - max(maxRGB(tgt), clip_thr)) over the image ]
           i.e. keep the lit content, and do not clip where the target is not clipped

BatchNorm is kept in inference mode in all arms; grad clip 0.01 as official.
Training is done fully on the GPU (the 485 LOL pairs are kept there as uint8).

  python scripts/train_highlight.py --arm hl --iters 10000 --out runs/hl
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from eval_lol import REPO, build_model, list_images, mx_utils  # noqa: E402
from basicsr.models.losses.losses import HybridLoss  # noqa: E402


def luma(x):  # B3HW
    return 0.2126 * x[:, 0:1] + 0.7152 * x[:, 1:2] + 0.0722 * x[:, 2:3]


def load_pairs(root, device):
    a, b = list_images(f"{root}/Train/input"), list_images(f"{root}/Train/target")
    assert [os.path.basename(p) for p in a] == [os.path.basename(p) for p in b] and a, (len(a), len(b))
    lq = torch.stack([torch.from_numpy(np.ascontiguousarray(mx_utils.load_img(p))) for p in a])
    gt = torch.stack([torch.from_numpy(np.ascontiguousarray(mx_utils.load_img(p))) for p in b])
    return lq.permute(0, 3, 1, 2).contiguous().to(device), gt.permute(0, 3, 1, 2).contiguous().to(device)


def sample_batch(lq, gt, bs, crop, g):
    """Random crops + one of the 8 dihedral transforms per sample (official geometric_augs)."""
    n, _, h, w = lq.shape
    idx = torch.randint(0, n, (bs,), generator=g).tolist()
    ys = torch.randint(0, h - crop + 1, (bs,), generator=g).tolist()
    xs = torch.randint(0, w - crop + 1, (bs,), generator=g).tolist()
    ts = torch.randint(0, 8, (bs,), generator=g).tolist()
    xb, yb = [], []
    for i, y, x, t in zip(idx, ys, xs, ts):
        a = lq[i, :, y:y + crop, x:x + crop].float() / 255
        b = gt[i, :, y:y + crop, x:x + crop].float() / 255
        if t & 1:
            a, b = a.flip(-1), b.flip(-1)
        if t & 2:
            a, b = a.flip(-2), b.flip(-2)
        if t & 4:
            a, b = a.transpose(-1, -2), b.transpose(-1, -2)
        xb.append(a)
        yb.append(b)
    return torch.stack(xb), torch.stack(yb)


def mixup(x, y, g, beta):
    """Official Mixing_Augment with use_identity=True: half of the batches are mixed."""
    if torch.randint(0, 2, (1,), generator=g).item() == 1:
        return x, y
    lam = float(np.random.default_rng(int(torch.randint(0, 2**31, (1,), generator=g))).beta(beta, beta))
    r = torch.randperm(x.shape[0], generator=g).to(x.device)
    return lam * x + (1 - lam) * x[r], lam * y + (1 - lam) * y[r]


def blob_mask(h, w, g, device):
    """Irregular soft blob inside a random box (not a clean rectangle, so the net cannot key on edges)."""
    lo = torch.rand(1, 1, 6, 6, generator=g)
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, 6), torch.linspace(-1, 1, 6), indexing="ij")
    field = lo - 0.6 * (yy ** 2 + xx ** 2)[None, None]          # biased towards the centre
    field = F.interpolate(field, size=(h, w), mode="bicubic", align_corners=True)
    return (field > field.flatten().quantile(0.45)).float().to(device)


def _blob_geometry(h, w, area, g):
    a = math.exp(math.log(area[0]) + torch.rand(1, generator=g).item() * (math.log(area[1]) - math.log(area[0])))
    a = a / 0.55                                               # blob fills ~55% of its box
    ar = math.exp((torch.rand(1, generator=g).item() * 2 - 1) * math.log(2.0))
    ph = max(8, min(h, int(round(math.sqrt(a * h * w / ar)))))
    pw = max(8, min(w, int(round(math.sqrt(a * h * w * ar)))))
    y0 = int(torch.randint(0, h - ph + 1, (1,), generator=g))
    x0 = int(torch.randint(0, w - pw + 1, (1,), generator=g))
    return y0, x0, ph, pw


def paste_lit(x, y, g, p, area, gain, feather, mode="v2", peak=(0.85, 1.0), gamma=(0.6, 1.0), max_scale=8.0):
    """Paste a soft-edged lit blob into the dark input. Applied after mixup.

    v1 (first Kaggle run): blob = clamp(gt * m), m ~ U(gain); target inside = the same content (identity).
       Many blobs were mid-tones, which taught the net not to brighten anything moderately bright.
    v2: blob = gt rescaled so its 95th-percentile maxRGB is ~U(peak), i.e. a near-saturated light source;
       target inside = s ** gamma, gamma ~ U(gamma): brighter, 0 -> 0 and 1 -> 1, monotone, never newly
       clipped, black level kept (an affine lift towards 1 would teach the grey look v1 showed).
       A blob whose content cannot reach 0.7 within max_scale is skipped.
    Returns (input, target, mask)."""
    b, _, h, w = x.shape
    mask = torch.zeros(b, 1, h, w, device=x.device)
    lit_in = y.clone()
    lit_tgt = y.clone()
    for i in range(b):
        if torch.rand(1, generator=g).item() >= p:
            continue
        y0, x0, ph, pw = _blob_geometry(h, w, area, g)
        m = torch.zeros(1, h, w, device=x.device)
        m[:, y0:y0 + ph, x0:x0 + pw] = blob_mask(ph, pw, g, x.device)[0]
        u1, u2 = torch.rand(1, generator=g).item(), torch.rand(1, generator=g).item()
        if mode == "v1":
            gi = gain[0] + u1 * (gain[1] - gain[0])
            lit_in[i] = lit_tgt[i] = torch.clamp(y[i] * gi, 0, 1)
        else:
            mx = y[i].amax(0)[m[0] > 0.5]
            q = torch.quantile(mx, 0.95).item() if mx.numel() else 0.0
            pk = peak[0] + u1 * (peak[1] - peak[0])
            sc = min(pk / max(q, 1e-6), max_scale)
            if q * sc < 0.7:
                continue
            src = torch.clamp(y[i] * sc, 0, 1)
            gm = gamma[0] + u2 * (gamma[1] - gamma[0])
            lit_in[i] = src
            lit_tgt[i] = src.clamp_min(1e-6) ** gm
        mask[i] = m
    if feather > 0:
        kk = 2 * feather + 1
        mask = F.avg_pool2d(F.pad(mask, (feather,) * 4, mode="replicate"), kk, stride=1)
    return (1 - mask) * x + mask * lit_in, (1 - mask) * y + mask * lit_tgt, mask


def highlight_term(out, tgt, r, clip_thr, beta, mode="v2", bright_tgt=0.7, margin=0.02):
    """L1 to the target on the pasted region r, plus an overshoot hinge.

    v1: hinge = mean over the image of relu(maxRGB(out) - max(maxRGB(tgt), clip_thr)). It stayed ~0 in the
        first run (outputs rarely pass 0.95 where the target is lower), so it did nothing.
    v2: hinge = mean, over pixels whose target maxRGB >= bright_tgt, of relu(maxRGB(out) - maxRGB(tgt) - margin):
        bright regions may not overshoot their target."""
    l1 = (r * (out - tgt).abs()).sum() / (3 * r.sum() + 1e-6)
    mo, mt = out.amax(1, keepdim=True), tgt.amax(1, keepdim=True)
    if mode == "v1":
        over = F.relu(mo - torch.clamp(mt, min=clip_thr)).mean()
    else:
        sel = (mt >= bright_tgt).float()
        over = (sel * F.relu(mo - mt - margin)).sum() / (sel.sum() + 1e-6)
    return l1 + beta * over, l1.detach(), over.detach()


def freeze_bn(model):
    """BatchNorm stays in inference mode in every arm (pasted blobs would otherwise shift batch stats)."""
    for m in model.modules():
        if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
            m.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["control", "aug", "hl"])
    ap.add_argument("--data", default=os.path.join(REPO, "data/LOLv1"))
    ap.add_argument("--opt", default=os.path.join(REPO, "Options/Multinex_LOL-v1.yaml"))
    ap.add_argument("--init", default=os.path.join(REPO, "pretrained_weights/Multinex_LOL-v1.pth"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--iters", type=int, default=10000)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-5, help="v1 run used 5e-5 and control lost 1.6 dB")
    ap.add_argument("--lr_min", type=float, default=1e-6)
    ap.add_argument("--grad_clip", type=float, default=0.01, help="official value")
    ap.add_argument("--mixup_beta", type=float, default=1.2)
    ap.add_argument("--no_mixup", action="store_true")
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--paste_mode", choices=["v1", "v2"], default="v2")
    ap.add_argument("--paste_p", type=float, default=0.25, help="v1 run used 0.5")
    ap.add_argument("--paste_area", type=float, nargs=2, default=[0.01, 0.16])
    ap.add_argument("--paste_gain", type=float, nargs=2, default=[0.6, 1.3], help="v1 only")
    ap.add_argument("--paste_peak", type=float, nargs=2, default=[0.85, 1.0], help="v2: blob p95 maxRGB in the input")
    ap.add_argument("--paste_gamma", type=float, nargs=2, default=[0.6, 1.0], help="v2: target = s ** gamma")
    ap.add_argument("--feather", type=int, default=4)
    ap.add_argument("--hinge", choices=["v1", "v2"], default="v2")
    ap.add_argument("--lam", type=float, default=0.2, help="v1 run used 1.0 and hl darkened everything")
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--clip_thr", type=float, default=0.95)
    ap.add_argument("--log_every", type=int, default=100)
    ap.add_argument("--save_every", type=int, default=1000)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    dev = torch.device(args.device)
    torch.manual_seed(args.seed)
    g_data = torch.Generator().manual_seed(args.seed)          # crops, flips, mixup: identical in every arm
    g_paste = torch.Generator().manual_seed(args.seed + 7)     # paste augmentation only

    model = build_model(args.opt, args.init, dev).train()
    freeze_bn(model)
    crit = HybridLoss(w_pixloss=1.0, w_perc=0.01, w_msssim=0.2)
    optim = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.999))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=args.iters, eta_min=args.lr_min)
    lq, gt = load_pairs(args.data, dev)
    print(f"[{args.arm}] {lq.shape[0]} pairs on {dev}; params {sum(p.numel() for p in model.parameters())}", flush=True)
    with open(os.path.join(args.out, "args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    log = open(os.path.join(args.out, "train_log.jsonl"), "w")
    t0, acc = time.time(), {}
    for it in range(1, args.iters + 1):
        x, y = sample_batch(lq, gt, args.bs, args.crop, g_data)
        if not args.no_mixup:
            x, y = mixup(x, y, g_data, args.mixup_beta)
        mask = torch.zeros_like(x[:, :1])
        if args.arm in ("aug", "hl"):
            x, y, mask = paste_lit(x, y, g_paste, args.paste_p, args.paste_area, args.paste_gain, args.feather,
                                   args.paste_mode, args.paste_peak, args.paste_gamma)

        out = model(x)
        loss_main = crit(out, y)  # same call order as the official optimize_parameters
        loss = loss_main
        parts = {"main": loss_main.detach()}
        if args.arm == "hl":
            hl, l1, over = highlight_term(out, y, mask, args.clip_thr, args.beta, args.hinge)
            loss = loss + args.lam * hl
            parts.update(hl=hl.detach(), hl_l1=l1, hl_over=over)
        optim.zero_grad(set_to_none=True)
        loss.backward()
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optim.step()
        sched.step()

        for k, v in parts.items():
            acc[k] = acc.get(k, 0.0) + float(v)
        if it % args.log_every == 0 or it == args.iters:
            n = args.log_every if it % args.log_every == 0 else it % args.log_every
            el = time.time() - t0
            rec = {"iter": it, "lr": sched.get_last_lr()[0], "sec": round(el, 1), "it_per_s": round(it / el, 3),
                   **{k: v / n for k, v in acc.items()}}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(json.dumps(rec), flush=True)
            acc = {}
        if args.save_every and it % args.save_every == 0 and it != args.iters:
            torch.save({"params": model.state_dict(), "iter": it}, os.path.join(args.out, f"iter_{it}.pth"))
    torch.save({"params": model.state_dict(), "iter": args.iters}, os.path.join(args.out, "final.pth"))
    print(f"[{args.arm}] done {args.iters} iters in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
