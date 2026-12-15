"""Training curves and per-checkpoint metrics for one downloaded Kaggle run.

  python tools/plot_run.py results/kaggle_a/full_<stamp>
writes <run>/training_curves.png and <run>/checkpoint_metrics.png
"""
import glob
import json
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RUN = os.path.abspath(sys.argv[1])
OUT = os.path.join(RUN, "out")
ARMS = ["control", "aug", "hl"]
COL = {"control": "#257de0", "aug": "#f47230", "hl": "#00b894"}   # categorical slots 1-3, fixed order
INK, INK2, GRID, REF = "#1f1f1f", "#6b6b6b", "#e6e6e6", "#8a8a8a"

plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
                     "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2})


def end_label(ax, x, y, text, color):
    ax.annotate(text, (x, y), xytext=(6, 0), textcoords="offset points", va="center", color=INK, fontsize=9)
    ax.plot([x], [y], "o", ms=5, color=color, mec="white", mew=1.5)


def train_log(arm):
    p = glob.glob(os.path.join(OUT, "runs", f"{arm}_s*", "train_log.jsonl"))[0]
    return [json.loads(ln) for ln in open(p) if ln.strip()]


# ---------- training curves ----------
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
ax = axes[0]
for arm in ARMS:
    L = train_log(arm)
    x, y = [r["iter"] for r in L], [r["main"] for r in L]
    ax.plot(x, y, color=COL[arm])
    end_label(ax, x[-1], y[-1], arm, COL[arm])
ax.set_title("Official loss on training batches (MSE + VGG + MS-SSIM)", loc="left", color=INK, fontsize=10.5)
ax.set_xlabel("iteration")
ax.set_xlim(0, 2900)

ax = axes[1]
L = train_log("hl")
x = [r["iter"] for r in L]
for key, name, c in (("hl_l1", "L1 on pasted bright patch", COL["hl"]), ("hl_over", "over-exposure hinge", INK2)):
    y = [r[key] for r in L]
    ax.plot(x, y, color=c, linestyle="-" if key == "hl_l1" else "--")
    end_label(ax, x[-1], y[-1], name, c)
ax.set_title("hl arm: the two extra loss terms", loc="left", color=INK, fontsize=10.5)
ax.set_xlabel("iteration")
ax.set_xlim(0, 3900)
fig.text(0.01, -0.02, "Logged every 100 iterations, batch 8, crop 256; Kaggle T4, seed 100. "
         "The hinge stays near 0 the whole run, so hl's extra effect comes from the patch L1.",
         color=INK2, fontsize=8.5)
fig.tight_layout()
fig.savefig(os.path.join(RUN, "training_curves.png"), dpi=170, bbox_inches="tight")
plt.close(fig)

# ---------- metrics per checkpoint ----------
def metric(kind, tag, key):
    if kind == "lol":
        return json.load(open(os.path.join(OUT, "eval/lol", f"{tag}_summary.json")))[key]
    return json.load(open(os.path.join(OUT, "eval/exdark", f"{tag}.json")))[key]


panels = [("lol", "psnr", "LOL-v1 eval15 PSNR (dB)", 1, ""),
          ("exdark", "bright_newly_clipped_0.98", "ExDark: bright pixels newly clipped (%)", 100, "lower = fewer blown highlights"),
          ("exdark", "dark_y_out", "ExDark: output brightness of dark pixels", 1, "guard: must not fall"),
          ("exdark", "y_out_mean_img", "ExDark: mean output brightness", 1, "")]
fig, axes = plt.subplots(1, 4, figsize=(15, 3.6))
for ax, (kind, key, title, scale, note) in zip(axes, panels):
    ref = metric(kind, "official", key) * scale
    ax.axhline(ref, color=REF, linestyle=":", linewidth=1.5)
    ax.annotate("official", (2750, ref), xytext=(-2, -11), textcoords="offset points", ha="right", color=INK2, fontsize=8.5)
    for arm in ARMS:
        tags = sorted(glob.glob(os.path.join(OUT, "eval/lol" if kind == "lol" else "eval/exdark",
                                             f"{arm}_s*_it*{'_summary' if kind == 'lol' else ''}.json")))
        pts = sorted((int(re.search(r"_it(\d+)", t).group(1)),
                      metric(kind, re.search(r"((?:control|aug|hl)_s\d+_it\d+)", t).group(1), key) * scale)
                     for t in tags)
        xs, ys = zip(*pts)
        ax.plot(xs, ys, color=COL[arm], marker="o", ms=5, mec="white", mew=1.2)
        ax.annotate(arm, (xs[-1], ys[-1]), xytext=(7, 0), textcoords="offset points", va="center", color=INK, fontsize=9)
    ax.set_title(title, loc="left", color=INK, fontsize=10)
    if note:
        ax.text(0.0, -0.22, note, transform=ax.transAxes, color=INK2, fontsize=8.5)
    ax.set_xlim(1400, 2750)
    ax.set_xticks([1500, 1750, 2000, 2250, 2500])
    ax.set_xlabel("checkpoint (iteration)")
fig.text(0.01, -0.06, "ExDark test set, 2,563 images (never trained on). One seed; points are the last 5 checkpoints "
         "of each run, so the spread is checkpoint noise, not seed variance.", color=INK2, fontsize=8.5)
fig.tight_layout()
fig.savefig(os.path.join(RUN, "checkpoint_metrics.png"), dpi=170, bbox_inches="tight")
print("wrote", os.path.join(RUN, "training_curves.png"), os.path.join(RUN, "checkpoint_metrics.png"))
