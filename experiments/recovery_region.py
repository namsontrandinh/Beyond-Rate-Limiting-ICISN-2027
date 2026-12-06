"""Recovery region (decision 11, 02/12): x = base load rho (x mu0), y = trigger duration (s), colour = G_frac,
contour where M > 0 (some time labelled metastable). S1-like trigger (1.5 mu0), S1 client (d = 1 s, K = 1),
protocol E (B0 until t_on, then the controller; t_on capped at 120 s when B0 never gets stuck).

One panel per controller: B0 (no control), B1 (best lambda-only on the C2 train scenarios),
B4 (best fixed 3-variable config on the C2 train scenarios).

  python experiments/recovery_region.py --b1 lam0.3_thinf_FIFO --b4 laminf_th0.5_LIFO --seeds 5
Output: results/recovery_region.csv (+ the figure is drawn separately, see plot in the analysis cell)
"""
from __future__ import annotations

import argparse
import dataclasses
from multiprocessing import Pool

import numpy as np
import pandas as pd

from common import ROOT, escape_t_on, mu0, run_episode, scenario, service

RHOS = (0.50, 0.55, 0.60, 0.65, 0.70, 0.75)
DURS = (1, 2, 5, 10, 20, 40)
INF = float("inf")


def parse(name: str) -> dict:
    """'lam1.1_th0.5_LIFO' -> fixed controller spec; 'B0' -> no control."""
    if name == "B0":
        return {"kind": "fixed"}
    lam, th, p = name.split("_")
    f = lambda x: INF if x == "inf" else float(x)
    return {"kind": "fixed", "lam_mult": f(lam[3:]), "theta_mult": f(th[2:]), "policy": p}


def make_scenario(rho: float, dur: float):
    sc = scenario("S1")
    t0 = sc.trigger[0]
    return dataclasses.replace(sc, name=f"S1_rho{rho:g}_d{dur:g}", trigger=[t0, t0 + dur],
                               segments=[[0.0, t0, rho], [t0, t0 + dur, 1.5], [t0 + dur, sc.T, rho]])


def job(args):
    label, cname, rho, dur, seed, mu = args
    sc, svc = make_scenario(rho, dur), service()
    t_on, capped = escape_t_on(sc, svc, mu, seed)
    m = run_episode(sc, svc, mu, parse(cname), seed, t_on=t_on)
    return dict(controller=label, config=cname, rho=rho, dur=dur, seed=seed, t_on=t_on, capped=capped,
                G_frac=m["G_frac"], M=m["M"], recovered=m["recovered"], recovery_time=m["recovery_time"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--b1", required=True)
    ap.add_argument("--b4", required=True)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--procs", type=int, default=None)
    ap.add_argument("--out", default=str(ROOT / "results" / "recovery_region.csv"))
    a = ap.parse_args()
    mu = mu0()
    ctrls = [("B0", "B0"), ("B1", a.b1), ("B4", a.b4)]
    jobs = [(lab, c, r, d, 8000 + s, mu) for lab, c in ctrls for r in RHOS for d in DURS for s in range(a.seeds)]
    with Pool(a.procs) as p:
        df = pd.DataFrame(p.map(job, jobs, chunksize=4))
    df.to_csv(a.out, index=False)
    print(df.groupby(["controller", "rho", "dur"])[["G_frac", "M"]].mean().unstack("dur").round(2).to_string())


if __name__ == "__main__":
    main()
