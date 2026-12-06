"""Stage 1 of simulator calibration: fit the steady-state part of the xi model to the PC load test.

Targets: throughput per second measured on the PC (jvm_testbed/phaseA/loadtest_mu0.py ->
runs/loadtest_mu0.csv), per heap and rate. The steady state does not depend on the GC filter
time constants (tau_up, tau_down), so only cpu_work, gc_base, gc_beta are searched here.
Stage 2 (fit_xi.py, on trigger runs) then fits tau_up / tau_down with these three fixed.

Loss = mean over target points of ((thru_sim - thru_pc) / offered)^2, 1 seed per point
(the steady-state throughput of the simulator is nearly deterministic).

  python experiments/fit_loadcurve.py PC_LOADTEST_CSV [--samples 400] [--rates ...]
"""
from __future__ import annotations

import argparse
from multiprocessing import Pool

import numpy as np
import pandas as pd

from common import ROOT
from sim_loadcurve import one

RANGES = {"cpu_work": (0.0022, 0.0036), "gc_base": (0.4, 1.3), "gc_beta": (0.3, 1.6)}   # narrowed around stage-1 coarse fit


def loss(args):
    params, targets = args
    err = []
    for _, t in targets.iterrows():
        r = one((int(t["heap"].rstrip("m")), int(t["rps"]), 1000, params))
        err.append(((r["thru_ps"] - t["thru_ps"]) / t["offered_ps"]) ** 2)
    return {**params, "loss": float(np.mean(err)), "max_abs_rel": float(np.sqrt(np.max(err)))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pc_csv")
    ap.add_argument("--samples", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rates", type=int, nargs="*", default=None,
                    help="restrict targets to these rates (default: all in the csv)")
    ap.add_argument("--out", default=str(ROOT / "results" / "fit_loadcurve.csv"))
    a = ap.parse_args()
    tg = pd.read_csv(a.pc_csv)[["heap", "rps", "offered_ps", "thru_ps"]]
    if a.rates:
        tg = tg[tg["rps"].isin(a.rates)]
    rng = np.random.default_rng(a.seed)
    cands = [{k: float(rng.uniform(*v)) for k, v in RANGES.items()} for _ in range(a.samples)]
    with Pool() as p:
        res = pd.DataFrame(p.map(loss, [(c, tg) for c in cands])).sort_values("loss")
    res.to_csv(a.out, index=False)
    print(res.head(10).to_string(index=False))
    best = res.iloc[0]
    print("\nbest:", {k: round(best[k], 4) for k in RANGES}, "loss", round(best["loss"], 5))


if __name__ == "__main__":
    main()
