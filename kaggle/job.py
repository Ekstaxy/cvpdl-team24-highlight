"""Everything that runs inside the Kaggle kernel: train all arms, evaluate, summarise.

  python kaggle/job.py --mode timing     # ~300 iters per arm, small eval: measures speed
  python kaggle/job.py --mode full       # the real run

Output tree (copied back by tools/kaggle_run.py):
  out/runs/<arm>_s<seed>/{args.json,train_log.jsonl,stdout.log,iter_*.pth,final.pth}
  out/eval/lol/<tag>_summary.json        LOL-v1 eval15 PSNR/SSIM/LPIPS
  out/eval/exdark/<tag>.json (+ per-image CSV)   real-scene highlight metrics
  out/eval/probe/<tag>/probe.json        paste-patch probe (sanity check only)
  out/summary.md, out/summary.json, out/timings.json, out/status.txt
"""
import argparse
import concurrent.futures as cf
import csv
import glob
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
REPO = os.path.join(ROOT, "multinex")
PY = sys.executable
OUT = os.path.abspath(os.environ.get("JOB_OUT", "/kaggle/working/out"))
OFFICIAL = os.path.join(REPO, "pretrained_weights/Multinex_LOL-v1.pth")
INPUT = os.environ.get("JOB_INPUT", "/kaggle/input")      # overrides only for a local dry run
DEV = os.environ.get("JOB_DEVICE", "cuda")
T = {}


def status(msg):
    print(f"[job {time.strftime('%H:%M:%S')}] {msg}", flush=True)
    with open(os.path.join(OUT, "status.txt"), "a") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}\n")


def sh(cmd, log=None, env=None):
    e = dict(os.environ, **(env or {}))
    with open(log, "w") if log else open(os.devnull, "w") as f:
        p = subprocess.run(cmd, stdout=f if log else None, stderr=subprocess.STDOUT if log else None, env=e, cwd=ROOT)
    if p.returncode:
        tail = open(log).read()[-3000:] if log else ""
        raise RuntimeError(f"failed ({p.returncode}): {' '.join(cmd)}\n{tail}")


def find_dir(pattern):
    hits = sorted(glob.glob(pattern, recursive=True))
    if not hits:
        raise FileNotFoundError(pattern)
    return hits[0]


def setup_data():
    our = find_dir(INPUT + "/**/our485")
    ev = os.path.join(os.path.dirname(our), "eval15")
    lol = os.path.join(REPO, "data/LOLv1")
    for split, src in (("Train", our), ("Test", ev)):
        os.makedirs(os.path.join(lol, split), exist_ok=True)
        for a, b in (("input", "low"), ("target", "high")):
            d = os.path.join(lol, split, a)
            if not os.path.exists(d):
                os.symlink(os.path.join(src, b), d)
    assert len(os.listdir(os.path.join(lol, "Train/input"))) == 485
    assert len(os.listdir(os.path.join(lol, "Test/input"))) == 15
    exd = os.path.dirname(os.path.dirname(find_dir(INPUT + "/**/Bicycle/2015_00001.*")))
    status(f"LOL from {os.path.dirname(our)}; ExDark from {exd}")
    return exd


def gpus():
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout
    except FileNotFoundError:
        out = ""
    return max(1, out.count("GPU "))


def train_all(runs, iters, save_every, n_gpu):
    t0 = time.time()
    procs = []
    for i, (arm, seed) in enumerate(runs):
        d = os.path.join(OUT, "runs", f"{arm}_s{seed}")
        os.makedirs(d, exist_ok=True)
        cmd = [PY, "scripts/train_highlight.py", "--arm", arm, "--seed", str(seed), "--iters", str(iters),
               "--save_every", str(save_every), "--log_every", str(min(100, save_every)), "--out", d, "--device", DEV]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(i % n_gpu))
        procs.append((arm, seed, subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=open(os.path.join(d, "stdout.log"), "w"),
                                                  stderr=subprocess.STDOUT)))
    status(f"training {len(procs)} runs x {iters} iters on {n_gpu} GPU(s)")
    last = time.time()
    while any(p.poll() is None for *_, p in procs):
        time.sleep(30)
        if time.time() - last > 600:
            last = time.time()
            prog = []
            for arm, seed, _ in procs:
                lg = os.path.join(OUT, "runs", f"{arm}_s{seed}", "train_log.jsonl")
                ln = open(lg).read().strip().splitlines() if os.path.exists(lg) else []
                prog.append(f"{arm}_s{seed}:{json.loads(ln[-1])['iter'] if ln else 0}")
            status("progress " + " ".join(prog))
    bad = [(a, s) for a, s, p in procs if p.returncode]
    if bad:
        raise RuntimeError(f"training failed: {bad}; see out/runs/*/stdout.log")
    T["train_sec"] = round(time.time() - t0, 1)
    status(f"training done in {T['train_sec']:.0f}s")


def eval_one(tag, weights, gpu, exd, exdark_limit, do_probe):
    env = {"CUDA_VISIBLE_DEVICES": str(gpu)}
    lg = os.path.join(OUT, "eval", "logs")
    os.makedirs(lg, exist_ok=True)
    t0 = time.time()
    sh([PY, "scripts/eval_lol.py", "--weights", weights, "--tag", tag, "--out", os.path.join(OUT, "eval/lol"),
        "--device", DEV, "--no_save"], os.path.join(lg, f"lol_{tag}.log"), env)
    t1 = time.time()
    cmd = [PY, "scripts/exdark_highlight.py", "--weights", weights, "--tag", tag, "--img_root", exd,
           "--out", os.path.join(OUT, "eval/exdark"), "--device", DEV]
    if exdark_limit:
        cmd += ["--limit", str(exdark_limit)]
    sh(cmd, os.path.join(lg, f"exdark_{tag}.log"), env)
    t2 = time.time()
    if do_probe:
        sh([PY, "scripts/probe_highlight.py", "--weights", weights, "--tag", tag, "--out", os.path.join(OUT, "eval/probe"),
            "--threads", "2", "--device", DEV], os.path.join(lg, f"probe_{tag}.log"), env)
    return tag, round(t1 - t0, 1), round(t2 - t1, 1), round(time.time() - t2, 1)


def evaluate(runs, ckpt_iters, final_iter, exd, exdark_limit, n_gpu):
    jobs = [("official", OFFICIAL, True)]
    for arm, seed in runs:
        d = os.path.join(OUT, "runs", f"{arm}_s{seed}")
        for it in ckpt_iters:
            w = os.path.join(d, "final.pth" if it == final_iter else f"iter_{it}.pth")
            jobs.append((f"{arm}_s{seed}_it{it}", w, it == final_iter))
    status(f"evaluating {len(jobs)} checkpoints")
    t0, times = time.time(), []
    with cf.ThreadPoolExecutor(max_workers=2 * n_gpu) as ex:
        futs = [ex.submit(eval_one, tag, w, i % n_gpu, exd, exdark_limit, probe) for i, (tag, w, probe) in enumerate(jobs)]
        for f in cf.as_completed(futs):
            times.append(f.result())
            status(f"eval {times[-1][0]} lol {times[-1][1]}s exdark {times[-1][2]}s probe {times[-1][3]}s")
    T["eval_sec"] = round(time.time() - t0, 1)
    T["eval_per_ckpt"] = times


def load_rows(tag):
    with open(os.path.join(OUT, "eval/exdark", f"{tag}_per_image.csv")) as f:
        return [{k: (v if k == "stem" else float(v)) for k, v in r.items()} for r in csv.DictReader(f)]


def ratio_boot(ra, rb, num, den, n=2000, seed=0):
    """Paired bootstrap over images of (sum num / sum den)_b - (..)_a."""
    a_n, a_d = np.array([r[num] for r in ra]), np.array([r[den] for r in ra])
    b_n, b_d = np.array([r[num] for r in rb]), np.array([r[den] for r in rb])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(ra), (n, len(ra)))
    diff = b_n[idx].sum(1) / b_d[idx].sum(1) - a_n[idx].sum(1) / a_d[idx].sum(1)
    point = b_n.sum() / b_d.sum() - a_n.sum() / a_d.sum()
    return {"diff": float(point), "ci95": [float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))]}


def summarise(runs, ckpt_iters, final_iter):
    def lol(tag):
        return json.load(open(os.path.join(OUT, "eval/lol", f"{tag}_summary.json")))

    def exd(tag):
        return json.load(open(os.path.join(OUT, "eval/exdark", f"{tag}.json")))

    keys_lol = ["psnr", "ssim", "lpips"]
    keys_ex = ["bright_newly_clipped_0.98", "bright_newly_clipped_0.95", "bright_newly_clipped_0.90", "clipped_out_0.98",
               "bright_gain", "bright_contrast_kept_median", "dark_y_out", "y_out_mean_img"]
    res = {"official": {**{k: lol("official")[k] for k in keys_lol}, **{k: exd("official")[k] for k in keys_ex}}}
    arms = sorted({a for a, _ in runs}, key=["control", "aug", "hl"].index)
    for arm in arms:
        tags = [f"{arm}_s{s}_it{it}" for a, s in runs if a == arm for it in ckpt_iters]
        vals = {k: [lol(t)[k] for t in tags] for k in keys_lol}
        vals.update({k: [exd(t)[k] for t in tags] for k in keys_ex})
        res[arm] = {k: {"mean": float(np.mean(v)), "min": float(np.min(v)), "max": float(np.max(v)), "n": len(v)}
                    for k, v in vals.items()}
        probes = [json.load(open(p)) for p in glob.glob(os.path.join(OUT, "eval/probe", f"{arm}_s*_it{final_iter}", "probe.json"))]
        if probes:
            res[arm]["probe_patch_x1"] = [next(r for r in p["patch"] if r["patch_gain"] == 1.0) for p in probes]
    po = glob.glob(os.path.join(OUT, "eval/probe/official/probe.json"))
    if po:
        res["official"]["probe_patch_x1"] = next(r for r in json.load(open(po[0]))["patch"] if r["patch_gain"] == 1.0)

    # paired bootstrap on the final checkpoints (first seed of each arm), ExDark images as the unit
    boot = {}
    seed0 = {a: min(s for b, s in runs if b == a) for a in arms}
    rows = {a: load_rows(f"{a}_s{seed0[a]}_it{final_iter}") for a in arms}
    rows["official"] = load_rows("official")
    for a, b in [("control", "hl"), ("aug", "hl"), ("control", "aug"), ("official", "control")]:
        if a in rows and b in rows:
            boot[f"{b}-{a}"] = {"bright_newly_clipped_0.98": ratio_boot(rows[a], rows[b], "newly_0.98", "bright"),
                                "dark_y_out": ratio_boot(rows[a], rows[b], "dark_yout", "dark")}
    res["bootstrap_final"] = boot
    json.dump({"results": res, "timings": T}, open(os.path.join(OUT, "summary.json"), "w"), indent=2)

    def cell(v, k, pct=False):
        f = (lambda x: f"{100 * x:.2f}%") if pct else (lambda x: f"{x:.4f}")
        if isinstance(v, dict):
            return f"{f(v['mean'])} [{f(v['min'])}, {f(v['max'])}]"
        return f(v)

    pct = {"bright_newly_clipped_0.98", "bright_newly_clipped_0.95", "bright_newly_clipped_0.90", "clipped_out_0.98"}
    cols = keys_lol + keys_ex
    lines = ["# Member A highlight experiment (Kaggle)", "",
             f"checkpoints per arm: iters {ckpt_iters} x seeds; cells = mean [min, max] over them", "",
             "| arm | " + " | ".join(cols) + " |", "|" + "---|" * (len(cols) + 1)]
    for name in ["official"] + arms:
        lines.append(f"| {name} | " + " | ".join(cell(res[name][k], k, k in pct) for k in cols) + " |")
    lines += ["", "## Paired bootstrap, final checkpoints, ExDark test (2,000 resamples)", ""]
    for k, v in boot.items():
        for m, r in v.items():
            lines.append(f"- {k}  {m}: {r['diff']:+.4f}  CI95 [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}]")
    lines += ["", f"timings: {json.dumps({k: v for k, v in T.items() if k != 'eval_per_ckpt'})}"]
    open(os.path.join(OUT, "summary.md"), "w").write("\n".join(lines) + "\n")
    status("summary written")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["timing", "full"], required=True)
    ap.add_argument("--arms", nargs="+", default=["control", "aug", "hl"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[100])
    ap.add_argument("--iters", type=int, default=None)
    args = ap.parse_args()

    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    if args.mode == "timing":
        iters = args.iters or 300
        save_every = max(1, iters // 3)
        ckpt_iters, limit = [iters - save_every, iters], int(os.environ.get("JOB_EXDARK_LIMIT", 300))
    else:
        iters = args.iters or 10000
        save_every = 1000
        ckpt_iters = [iters - 4000, iters - 3000, iters - 2000, iters - 1000, iters]
        limit = 0
    T.update(mode=args.mode, iters=iters, arms=args.arms, seeds=args.seeds, exdark_limit=limit)
    exd = setup_data()
    n_gpu = gpus()
    T["gpus"] = n_gpu
    try:
        T["gpu_name"] = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                                       capture_output=True, text=True).stdout.strip()
    except FileNotFoundError:
        T["gpu_name"] = "none"
    runs = [(a, s) for s in args.seeds for a in args.arms]
    train_all(runs, iters, save_every, n_gpu)
    evaluate(runs, ckpt_iters, iters, exd, limit, n_gpu)
    T["total_sec"] = round(time.time() - t0, 1)
    summarise(runs, ckpt_iters, iters)
    json.dump(T, open(os.path.join(OUT, "timings.json"), "w"), indent=2)
    print(open(os.path.join(OUT, "summary.md")).read(), flush=True)


if __name__ == "__main__":
    main()
