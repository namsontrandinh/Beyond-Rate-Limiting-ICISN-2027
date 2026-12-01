"""Recovery region on S1: trigger amplitude (x mu0) x trigger duration (s), 8 x 8 grid.

For each cell and each controller (B1 = best lambda-only, B4 = best 3-variable; names read from
the sweep via analyze_c.best, or given explicitly) run N seeds of S1 with that trigger and record
the fraction of seeds that recover (meta definition) and that are healthy at the end.

  python experiments/recovery_region.py --sweep results/sweep_fixed.csv --seeds 10
  python experiments/recovery_region.py --b1 lam0.9_thinf_FIFO --b4 lam1.1_th0.5_LIFO --seeds 3
Output: results/recovery_region.csv, figures/fig_recovery_region.pdf
"""
from __future__ import annotations

import argparse
from multiprocessing import Pool

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import ROOT, mu0, run_episode, scenario, service  # noqa: E402
from metrics import LabelParams  # noqa: E402

AMPS = (1.1, 1.2, 1.3, 1.5, 1.75, 2.0, 2.5, 3.0)
DURS = (1, 2, 5, 10, 15, 20, 30, 40)
INF = float("inf")


def parse(name: str) -> dict:
    """'lam1.1_th0.5_LIFO' -> fixed controller spec."""
    lam, th, p = name.split("_")
    f = lambda x: INF if x == "inf" else float(x)
    return {"kind": "fixed", "lam_mult": f(lam[3:]), "theta_mult": f(th[2:]), "policy": p}


def job(args):
    label, cname, amp, dur, seed, mu, bucket, delta = args
    sc = scenario("S1")
    t0 = sc.trigger[0]
    sc.segments = [[0.0, t0, 0.8], [t0, t0 + dur, amp], [t0 + dur, sc.T, 0.8]]
    sc.trigger = [t0, t0 + dur]
    m = run_episode(sc, service(), mu, parse(cname), seed, bucket_s=bucket,
                    labels=LabelParams(delta=delta))
    return {"controller": label, "config": cname, "amp": amp, "dur": dur, "seed": seed,
            "recovered": m["recovered"], "healthy_at_end": m["healthy_at_end"], "G_frac": m["G_frac"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep")
    ap.add_argument("--b1")
    ap.add_argument("--b4")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--bucket", type=float, default=0.1)
    ap.add_argument("--tag", default="")
    ap.add_argument("--delta", type=float, default=1.0, help="label bin width delta (s)")
    ap.add_argument("--metric", default="recovered", choices=["recovered", "healthy_at_end", "G_frac"])
    ap.add_argument("--from-csv", default=None, help="only re-plot an existing result csv")
    a = ap.parse_args()
    if a.sweep:
        from analyze_c import TRAIN, best
        df = pd.read_csv(a.sweep)
        df = df[df["config"] != "B2_AIMD"]
        lam_only = [c for c in df["config"].unique() if c.endswith("_thinf_FIFO")]
        a.b1 = a.b1 or best(df, TRAIN, lam_only)
        a.b4 = a.b4 or best(df, TRAIN)
    if a.from_csv:
        res = pd.read_csv(a.from_csv)
        return plot(res, a)
    mu = mu0()
    jobs = [(lab, c, amp, dur, 50000 + i, mu, a.bucket, a.delta)
            for lab, c in (("B1 (λ only)", a.b1), ("B4 (λ, θ, p)", a.b4))
            for amp in AMPS for dur in DURS for i in range(a.seeds)]
    with Pool() as pool:
        rows = pool.map(job, jobs, chunksize=4)
    res = pd.DataFrame(rows)
    res.to_csv(ROOT / "results" / f"recovery_region{a.tag}.csv", index=False)
    plot(res, a)


def plot(res, a):
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.9), sharey=True)
    for ax, (lab, g) in zip(axes, res.groupby("controller", sort=False)):
        # paper definition: recovered = meta returns to 0 and stays 0 until T
        grid = g.groupby(["dur", "amp"])[a.metric].mean().unstack().loc[list(DURS), list(AMPS)]
        im = ax.imshow(grid.to_numpy(), origin="lower", cmap="Blues", vmin=0, vmax=1, aspect="auto")
        for (i, j), v in np.ndenumerate(grid.to_numpy()):
            ax.text(j, i, f"{v:.2f}"[1:] if v < 0.995 else "1", ha="center", va="center", fontsize=5.5,
                    color="white" if v > 0.6 else "#222222")
        ax.set_xticks(range(len(AMPS)), [f"{x:g}" for x in AMPS], fontsize=6.5)
        ax.set_yticks(range(len(DURS)), [str(x) for x in DURS], fontsize=6.5)
        ax.set_title(f"{lab}: {g['config'].iloc[0]}", fontsize=7)
        ax.set_xlabel("trigger load (× μ0)", fontsize=7)
        ax.tick_params(length=0)
    axes[0].set_ylabel("trigger duration (s)", fontsize=7)
    cb = fig.colorbar(im, ax=axes, fraction=0.03, pad=0.02)
    cb.set_label({"recovered": f"fraction recovered (meta, δ={a.delta:g} s)",
                  "healthy_at_end": "fraction healthy at end",
                  "G_frac": "mean G_frac"}[a.metric], fontsize=7)
    cb.ax.tick_params(labelsize=6)
    out = ROOT / "figures" / f"fig_recovery_region{a.tag}{'' if a.metric == 'recovered' else '_' + a.metric}"
    fig.savefig(f"{out}.pdf", bbox_inches="tight")
    fig.savefig(f"{out}.png", dpi=200, bbox_inches="tight")
    print(out)


if __name__ == "__main__":
    main()
