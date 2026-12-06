"""C4: mechanism check — why does theta + FIFO not help ESCAPE a stuck state (draft-B finding)?

Protocol E on S1 (base load given on the command line, spike 1.5 mu0 for 10 s at t = 60, d = 1, K = 1):
B0 until t_on (first meta = 1), then a fixed config. Besides the paper metrics on [t_on, T), it reports
the server's internal state averaged over [t_on + 10 s, T) from the simulator trace:
  running   tasks holding memory (the 100 worker slots)   -> where the heap pressure is
  U, h      heap fill and GC overhead factor              -> whether capacity came back
  queue     waiting attempts;  drop_rate / reject_rate    -> what theta / lambda actually removed
Hypothesis to test: with theta + FIFO the queue is cut but all 100 workers stay busy on attempts that
are still younger than theta yet already older than d (they time out anyway), so U and h stay high.

  python experiments/mechanism_theta.py --bases 0.8 0.75 --seeds 5 --out results/mechanism_theta.csv
"""
from __future__ import annotations

import argparse
import dataclasses
from multiprocessing import Pool

import numpy as np
import pandas as pd

from common import ROOT, escape_t_on, mu0, run_episode, scenario, service

INF = float("inf")
CONFIGS = {
    "B0":              dict(kind="fixed"),
    "lam0.7":          dict(kind="fixed", lam_mult=0.7, theta_mult=INF, policy="FIFO"),
    "lam0.5":          dict(kind="fixed", lam_mult=0.5, theta_mult=INF, policy="FIFO"),
    "th_d_FIFO":       dict(kind="fixed", lam_mult=INF, theta_mult=1.0, policy="FIFO"),
    "th_d/2_FIFO":     dict(kind="fixed", lam_mult=INF, theta_mult=0.5, policy="FIFO"),
    "th_d_ORIG":       dict(kind="fixed", lam_mult=INF, theta_mult=1.0, policy="ORIG"),
    "th_d_LIFO":       dict(kind="fixed", lam_mult=INF, theta_mult=1.0, policy="LIFO"),
    "lam0.7_th_d_ORIG": dict(kind="fixed", lam_mult=0.7, theta_mult=1.0, policy="ORIG"),
}


def s1_with_base(base: float):
    sc = scenario("S1")
    segs = [[a, b, (base if abs(m - 0.8) < 1e-9 else m)] for a, b, m in sc.segments]
    return dataclasses.replace(sc, segments=segs, name=f"S1_base{base:g}")


def job(args):
    base, name, seed = args
    sc, svc, mu = s1_with_base(base), service(), mu0()
    t_on, capped = escape_t_on(sc, svc, mu, seed)
    m, r = run_episode(sc, svc, mu, CONFIGS[name], seed, keep=True, t_on=t_on)
    tr = r.trace[r.trace["t"] >= t_on + 10]
    return dict(base=base, config=name, seed=seed, t_on=t_on, t_on_capped=capped,
                G_frac=m["G_frac"], M=m["M"], recovery_time=m["recovery_time"],
                running=tr["running"].mean(), U=tr["U"].mean(), h=tr["h"].mean(),
                queue=tr["queue_len"].mean(), goodput_rate=tr["goodput_rate"].mean(),
                drop_rate=tr["drop_rate"].mean(), reject_rate=tr["reject_rate"].mean(),
                arr_total_rate=tr["arr_total_rate"].mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bases", type=float, nargs="+", default=[0.8, 0.75])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", default=str(ROOT / "results" / "mechanism_theta.csv"))
    a = ap.parse_args()
    jobs = [(b, n, 5000 + s) for b in a.bases for n in CONFIGS for s in range(a.seeds)]
    with Pool() as p:
        df = pd.DataFrame(p.map(job, jobs))
    df.to_csv(a.out, index=False)
    g = df.groupby(["base", "config"], sort=False).agg(
        G_frac=("G_frac", "mean"), rec_s=("recovery_time", "median"), running=("running", "mean"),
        U=("U", "mean"), h=("h", "mean"), queue=("queue", "mean"), drop=("drop_rate", "mean"),
        reject=("reject_rate", "mean"), load_in=("arr_total_rate", "mean")).round(3)
    print(g.to_string())


if __name__ == "__main__":
    main()
