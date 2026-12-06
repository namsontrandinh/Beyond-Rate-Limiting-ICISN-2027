#!/usr/bin/env python3
"""Phase A step 2: recovery map of the PC testbed from the RPS x trigger grid.

Reads runs/summary_phaseA.csv (written by summarize.py) and keeps the grid_* runs.
Outcome per run, from the last 30 s of load (end_* columns of summarize.py):
  recovered  end goodput >= 0.9 * end arrivals  and  end queue < 1 s of load
  stuck      end goodput <  0.5 * end arrivals  and  queue not shrinking (slope >= 0)
  draining   anything else (backlog still being worked off at the end: slow recovery)
The cell label also shows the meta(t) recovery time (s after the trigger ends) when finite.
(Huang's criterion is kept in the csv for comparison only — decision 01/12.)

Usage: python3 grid_map.py runs [--mu0 256m=268 384m=318]
Outputs: runs/grid_map.csv, runs/grid_map.png, a text map on stdout.
"""
import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

COL = {"recovered": "#cfe3f7", "draining": "#f6c88f", "stuck": "#b3361f"}
TXT = {"recovered": "#16324f", "draining": "#4a2a00", "stuck": "#ffffff"}


def outcome(r) -> str:
    arr, gp, q, sl = r["end_arrivals_ps"], r["end_goodput_ps"], r["end_queued"], r["end_queue_slope_ps"]
    if gp >= 0.9 * arr and q < arr:
        return "recovered"
    if gp < 0.5 * arr and sl >= 0:
        return "stuck"
    return "draining"


def label(r) -> str:
    if r["outcome"] == "recovered":
        m = r.get("meta_recovery_s", np.nan)
        return "ok" if not np.isfinite(m) or m == 0 else f"ok {m:.0f}s"
    return "STUCK" if r["outcome"] == "stuck" else "drain"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", type=Path)
    ap.add_argument("--mu0", nargs="*", default=["256m=268", "384m=318"])
    a = ap.parse_args()
    mu0 = dict((k, float(v)) for k, v in (x.split("=") for x in a.mu0))
    df = pd.read_csv(a.runs / "summary_phaseA.csv")
    df = df[df["run"].str.startswith("grid_")].copy()
    if df.empty:
        raise SystemExit("no grid_* rows in summary_phaseA.csv — run summarize.py first")
    df["stall_s"] = df["trigger_ms"] / 1000
    df["load_frac"] = [round(r / mu0.get(h, math.nan), 2) for r, h in zip(df["rps"], df["heap"])]
    df["outcome"] = df.apply(outcome, axis=1)
    df["label"] = df.apply(label, axis=1)
    keep = ["heap", "rps", "load_frac", "stall_s", "outcome", "label", "meta_frac_after_trigger",
            "meta_recovery_s", "huang_success", "end_arrivals_ps", "end_goodput_ps", "end_queued",
            "end_queue_slope_ps", "end_gc_frac"]
    df = df[[c for c in keep if c in df]].sort_values(["heap", "rps", "stall_s"])
    df.to_csv(a.runs / "grid_map.csv", index=False)

    heaps = sorted(df["heap"].unique())
    for h in heaps:
        t = df[df["heap"] == h].pivot(index=["rps", "load_frac"], columns="stall_s", values="label")
        print(f"\nheap {h}  (mu0 = {mu0.get(h)})  rows: rps (x mu0), columns: stall length (s)")
        print(t.to_string())
    print("\ncounts:", df.groupby(["heap", "outcome"]).size().to_dict())

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(heaps), figsize=(6.2 * len(heaps), 3.6), squeeze=False)
    for ax, h in zip(axes[0], heaps):
        g = df[df["heap"] == h]
        rows = sorted(g["rps"].unique())
        cols = sorted(g["stall_s"].unique())
        for i, rps in enumerate(rows):
            for j, st in enumerate(cols):
                c = g[(g["rps"] == rps) & (g["stall_s"] == st)]
                if c.empty:
                    ax.add_patch(plt.Rectangle((j, i), 1, 1, fc="#eeeeee", ec="white", lw=2))
                    ax.text(j + .5, i + .5, "—", ha="center", va="center", fontsize=9, color="#888")
                    continue
                r = c.iloc[0]
                ax.add_patch(plt.Rectangle((j, i), 1, 1, fc=COL[r["outcome"]], ec="white", lw=2))
                ax.text(j + .5, i + .5, r["label"], ha="center", va="center", fontsize=9,
                        color=TXT[r["outcome"]])
        ax.set_xlim(0, len(cols)); ax.set_ylim(0, len(rows))
        ax.set_xticks(np.arange(len(cols)) + .5, [f"{c:g}" for c in cols])
        frac = {r: g[g["rps"] == r]["load_frac"].iloc[0] for r in rows}
        ax.set_yticks(np.arange(len(rows)) + .5, [f"{r}  ({frac[r]:.2f}μ0)" for r in rows])
        ax.set_xlabel("stall length (s)"); ax.set_ylabel("load (RPS)")
        ax.set_title(f"heap {h}, μ0 = {mu0.get(h):g} req/s", fontsize=10)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(length=0)
    handles = [plt.Rectangle((0, 0), 1, 1, fc=COL[k]) for k in COL]
    fig.legend(handles, ["recovered (ok + meta recovery time)", "still draining at end", "stuck"],
               loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, .08, 1, 1))
    fig.savefig(a.runs / "grid_map.png", dpi=130)
    print(f"\nwrote {a.runs/'grid_map.csv'} and {a.runs/'grid_map.png'}")


if __name__ == "__main__":
    main()
