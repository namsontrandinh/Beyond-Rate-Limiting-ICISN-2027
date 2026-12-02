#!/usr/bin/env python3
"""Step E1: mu0 of the CONTROLLED program, same rule as jvm_testbed/phaseA/loadtest_mu0.py
(stable: thru >= 0.97 * offered and backlog growth <= 0.02 * offered per s; mu0 = highest stable
offered rate; overload thru = median thru of the unstable runs). Reads runs/load_r*/events.csv.

  python3 ctl_loadtest_mu0.py runs [--skip 30]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def one(run: Path, skip: float) -> dict:
    e = pd.read_csv(run / "events.csv")
    arr = np.sort(e.loc[e["type"] == "arrive", "t"].to_numpy())
    comp = np.sort(e.loc[e["type"] == "complete", "t"].to_numpy())
    t0, t1 = arr.min() + skip, arr.max()
    L = t1 - t0
    offered = ((arr >= t0) & (arr < t1)).sum() / L
    thru = ((comp >= t0) & (comp < t1)).sum() / L
    grid = np.arange(np.ceil(t0), np.floor(t1))
    backlog = np.searchsorted(arr, grid, side="right") - np.searchsorted(comp, grid, side="right")
    slope = float(np.polyfit(grid, backlog, 1)[0])
    rps = int(run.name.split("_r")[1])
    return dict(rps=rps, offered_ps=round(offered, 1), thru_ps=round(thru, 1), backlog_slope=round(slope, 2),
                stable=bool(thru >= 0.97 * offered and slope <= 0.02 * offered))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", type=Path)
    ap.add_argument("--skip", type=float, default=30.0)
    a = ap.parse_args()
    rs = sorted(d for d in a.runs.glob("load_r*") if (d / "events.csv").exists())
    df = pd.DataFrame([one(r, a.skip) for r in rs]).sort_values("rps")
    df.to_csv(a.runs / "ctl_loadtest_mu0.csv", index=False)
    print(df.to_string(index=False))
    st, un = df[df["stable"]], df[~df["stable"]]
    print(f"\nmu0_ctl = {st['offered_ps'].max():.1f}/s (rps {st['rps'].max() if len(st) else None}), "
          f"first unstable rps = {un['rps'].min() if len(un) else None}, "
          f"overload thru = {un['thru_ps'].median() if len(un) else float('nan'):.1f}/s")


if __name__ == "__main__":
    main()
