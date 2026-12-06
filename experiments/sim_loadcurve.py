"""Load curve of the simulator, measured with the SAME rule as jvm_testbed/phaseA/loadtest_mu0.py,
so it can be put next to the PC load test (calibration target, step A -> B).

Per (heap, rate): constant Poisson load, no controller (B0), no client timeout / retries (as in
Huang's program), T = 150 s, steady window [30 s, T).
  thru     completions per second in the window
  slope    growth per second of (arrived - completed), linear fit
  stable   thru >= 0.97 * offered and slope <= 0.02 * offered
mu0_stable = highest stable rate; overload = median thru of the unstable rates.

  python experiments/sim_loadcurve.py [--heaps 256 384] [--rates 100 150 ...] [--seeds 2]
            [--set gc_base=0.8 gc_beta=0.6 ...]   -> results/sim_loadcurve.csv
"""
from __future__ import annotations

import argparse
import dataclasses
from multiprocessing import Pool

import numpy as np
import pandas as pd

from common import ROOT, Fixed, Simulator, flat_scenario, service
from sim.config import ClientConfig
from metrics import attempt_table

SKIP, T = 30.0, 150.0


def one(args):
    heap, rate, seed, overrides = args
    svc = dataclasses.replace(service(), heap_mb=float(heap), **overrides)
    # Huang's load test has no client timeout and no retries: one attempt per request
    sc = flat_scenario(rate, T=T, client=ClientConfig(timeout=30.0, max_retries=0))  # timeout only sets the run tail (T + 30 s); the server keeps every attempt
    r = Simulator(sc, svc, 1.0, Fixed(), seed, record_log=True).run()
    att = attempt_table(r.log)
    ta, tc = att["t_arrive"].to_numpy(), att["t_complete"].to_numpy()
    L = T - SKIP
    offered = ((ta >= SKIP) & (ta < T)).sum() / L
    thru = ((tc >= SKIP) & (tc < T)).sum() / L
    grid = np.arange(SKIP, T)
    a = np.searchsorted(np.sort(ta), grid, side="right")
    c = np.searchsorted(np.sort(tc[~np.isnan(tc)]), grid, side="right")
    slope = float(np.polyfit(grid, a - c, 1)[0])
    return dict(heap=f"{heap}m", rps=rate, seed=seed, offered_ps=round(offered, 1),
                thru_ps=round(thru, 1), backlog_slope=round(slope, 2),
                stable=bool(thru >= 0.97 * offered and slope <= 0.02 * offered))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--heaps", type=int, nargs="+", default=[256, 384])
    ap.add_argument("--rates", type=int, nargs="+",
                    default=[100, 150, 200, 250, 300, 350, 400, 450, 500])
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--set", nargs="*", default=[], help="ServiceConfig overrides key=value")
    ap.add_argument("--out", default=str(ROOT / "results" / "sim_loadcurve.csv"))
    a = ap.parse_args()
    ov = {k: float(v) for k, v in (kv.split("=") for kv in a.set)}
    jobs = [(h, r, 1000 + s, ov) for h in a.heaps for r in a.rates for s in range(a.seeds)]
    with Pool() as p:
        df = pd.DataFrame(p.map(one, jobs))
    g = (df.groupby(["heap", "rps"])
           .agg(offered_ps=("offered_ps", "mean"), thru_ps=("thru_ps", "mean"),
                backlog_slope=("backlog_slope", "mean"), stable=("stable", "all"))
           .reset_index())
    g.to_csv(a.out, index=False)
    print(g.to_string(index=False))
    for heap, h in g.groupby("heap"):
        st, un = h[h["stable"]], h[~h["stable"]]
        mu = st["offered_ps"].max() if len(st) else float("nan")
        ov_thru = un["thru_ps"].median() if len(un) else float("nan")
        print(f"heap {heap}: mu0_stable={mu:.1f}  overload_thru={ov_thru:.1f}  ratio={ov_thru / mu:.2f}")


if __name__ == "__main__":
    main()
