"""Headroom check (reference only, NOT a paper baseline): a hand-made two-phase policy under protocol E.

From t_on: phase 1 = lambda lam1 * mu0, theta = d/2, LIFO for `hold` s (drain, let GC recover),
then phase 2 = lambda inf, theta = d/2, LIFO. Compared with B4 (= phase 2 from t_on).
Reports G, G_frac, healthy_at_end and the server state over the last 30 s (GC factor h, busy workers).

  python experiments/two_phase.py --scenarios S1 S4 --seeds 5 --out results/C2/two_phase_headroom.csv
"""
from __future__ import annotations

import argparse
from multiprocessing import Pool

import pandas as pd

from common import ROOT, Simulator, escape_t_on, mu0, scenario, service
from controllers import Delayed
from metrics import episode_metrics
from sim.config import INF, Control

VARIANTS = [(None, 0), (0.5, 20), (0.5, 40), (0.6, 40), (0.6, 80), (0.3, 30)]


class TwoPhase:
    interval = 1.0

    def __init__(self, lam1, hold, mu):
        self.lam1, self.hold, self.mu = lam1, hold, mu

    def reset(self, ctx):
        self.d, self.t0 = ctx["d"], None
        return Control(INF, INF, "FIFO")

    def decide(self, t, obs):
        if self.t0 is None:
            self.t0 = t
        if self.lam1 is not None and t - self.t0 < self.hold:
            return Control(self.lam1 * self.mu, 0.5 * self.d, "LIFO")
        return Control(INF, 0.5 * self.d, "LIFO")


def job(args):
    scen, seed, lam1, hold = args
    mu, sc, svc = mu0(), scenario(scen), service()
    ton = escape_t_on(sc, svc, mu, seed)[0]
    r = Simulator(sc, svc, mu, Delayed(TwoPhase(lam1, hold, mu), ton), seed).run(bucket_s=1.0)
    m = episode_metrics(r.log, sc.T, mu, sc.client.timeout, ton, t_from=ton)
    tr = r.trace[r.trace.t >= sc.T - 30]
    return dict(scen=scen, seed=seed, variant=f"lam{lam1}x{hold}s" if lam1 else "B4 (laminf_th0.5_LIFO)",
                G=m["G"], G_frac=m["G_frac"], healthy_end=m["healthy_at_end"], h_end=tr.h.mean(),
                running_end=tr.running.mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenarios", nargs="+", default=["S1", "S4"])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", default=str(ROOT / "results" / "C2" / "two_phase_headroom.csv"))
    a = ap.parse_args()
    jobs = [(s, 1000 + i, l, h) for s in a.scenarios for i in range(a.seeds) for l, h in VARIANTS]
    with Pool() as p:
        df = pd.DataFrame(p.map(job, jobs))
    df.to_csv(a.out, index=False)
    print(df.groupby(["scen", "variant"])[["G", "G_frac", "healthy_end", "h_end", "running_end"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
