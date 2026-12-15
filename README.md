# CVPDL Team 24 — Member A: highlight-protection fine-tune of Multinex (Kaggle runner)

Three arms, same budget, same start (official `Multinex_LOL-v1.pth`), same crops/flips/mixup order:

| arm | what changes |
|---|---|
| `control` | official HybridLoss (MSE + 0.01 VGG + 0.2 MS-SSIM) only |
| `aug` | + paste a well-lit blob of the GT (gain 0.6–1.3) into the dark input after mixup; target there = that content |
| `hl` | `aug` + highlight term: L1 on the pasted blob + hinge on maxRGB(out) above max(maxRGB(gt), 0.95) |

BatchNorm frozen (inference mode) in all arms; grad clip 0.01 as official; Adam, cosine LR 5e-5 → 1e-6.

Evaluation per checkpoint (last 5 checkpoints of each run, no selection on test):
LOL-v1 eval15 PSNR/SSIM/LPIPS, ExDark test (2,563 images, never trained on) highlight metrics
(share of lit-but-unclipped pixels that get clipped at 0.90/0.95/0.98, brightness gain and contrast kept in lit
regions, output brightness of dark pixels), paste-patch probe on eval15 (sanity check only), paired bootstrap.

Run from the team machine:

```bash
python tools/kaggle_run.py --mode timing      # speed test
python tools/kaggle_run.py --mode full --seeds 100 200
```

Kaggle datasets: `soumikrakshit/lol-dataset` (identical to LOL-v1), `washingtongold/exdark-dataset` (identical to ExDark).
Multinex code is cloned from `albrateanu/multinex` at a pinned commit (non-commercial license; not redistributed here).
