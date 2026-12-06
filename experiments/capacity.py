"""mdp.md sections 1.1 (feature 13) and 7 / decision 35: the healthy service time S0 and the
capacity index C = median service time over the last 30 s / S0.

  python experiments/capacity.py s0                    # measure S0 at rho0 = 0.70 mu0, no trigger
  python experiments/capacity.py c2 --seeds 20         # C for B0, B1, B2, B4 and the two-phase
                                                       # reference, protocol E, C2 test seeds, S1-S7

S0 is written to results/calibration.json (key "S0_service_median_s").
S0 = median of (complete - start) over all completions in [30, 300) s, pooled over 5 seeds, at a flat
load of 0.70 mu0 (the base load rho0 of S1-S6) with no trigger.
"""
from __future__ import annotations

import argparse
import json
from multiprocessing import Pool

import numpy as np
import pandas as pd

from common import CALIB_FILE, ROOT, Simulator, escape_t_on, make_controller, mu0, scenario, service
from controllers import Delayed
from metrics import attempt_table, capacity_C, episode_metrics
from sim.config import INF, Scenario

from two_phase import TwoPhase
from sweep import ALL

RHO0 = 0.70
S0_SEEDS = [900001, 900002, 900003, 900004, 900005]   # not used anywhere else


def _s0_job(seed):
    mu = mu0()
    base = scenario("S1")
    sc = Scenario(name="flat_rho0", T=300.0, segments=[[0.0, 300.0, RHO0]], client=base.client)
    r = Simulator(sc, service(), mu, make_controller({"kind": "fixed"}), seed).run(bucket_s=1.0)
    att = attempt_table(r.log)
    c = att[(att.t_complete >= 30.0) & (att.t_complete < 300.0)]
    return (c.t_complete - c.t_start).to_numpy(), float(r.trace.h[r.trace.t >= 30].mean())


def measure_s0():
    with Pool() as pool:
        out = pool.map(_s0_job, S0_SEEDS)
    svc = np.concatenate([o[0] for o in out])
    per_seed = [float(np.median(o[0])) for o in out]
    s0 = float(np.median(svc))
    cal = json.loads(CALIB_FILE.read_text())
    cal["S0_service_median_s"] = s0
    cal["S0_note"] = ("median (complete - start), completions in [30,300) s, flat 0.70 mu0, no trigger, "
                      f"seeds {S0_SEEDS} (mdp.md 1.1 / decision 35)")
    CALIB_FILE.write_text(json.dumps(cal, indent=1))
    print(f"S0 = {s0:.4f} s  (per seed: {[round(x, 4) for x in per_seed]}, n = {len(svc)}, "
          f"mean h = {np.mean([o[1] for o in out]):.3f})")
    return s0


# controllers for the C table (mdp.md section 11.1): B0, B1, B2, B4 and the two two-phase candidates
CTRLS = {
    "B0": lambda mu: make_controller({"kind": "fixed"}),
    "B1 lam0.3_thinf_FIFO": lambda mu: make_controller({"kind": "fixed", "lam_mult": 0.3}),
    "B2 AIMD": lambda mu: make_controller({"kind": "aimd"}),
    "B4 lam0.7_th0.5_LIFO": lambda mu: make_controller({"kind": "fixed", "lam_mult": 0.7,
                                                        "theta_mult": 0.5, "policy": "LIFO"}),
    "two-phase lam0.5x20s": lambda mu: TwoPhase(0.5, 20, mu),
    "two-phase lam0.6x40s": lambda mu: TwoPhase(0.6, 40, mu),
}


def _c_job(args):
    scen, seed, name, s0 = args
    mu, sc, svc = mu0(), scenario(scen), service()
    ton = escape_t_on(sc, svc, mu, seed)[0]
    r = Simulator(sc, svc, mu, Delayed(CTRLS[name](mu), ton), seed).run(bucket_s=1.0)
    att = attempt_table(r.log)
    m = episode_metrics(r.log, sc.T, mu, sc.client.timeout, ton, t_from=ton, att=att)
    tr = r.trace[r.trace.t >= sc.T - 30]
    return dict(controller=name, scenario=scen, seed=seed, t_on=ton, G_frac=m["G_frac"],
                healthy_at_end=m["healthy_at_end"], C=capacity_C(r.log, sc.T, s0, att=att),
                h_end=float(tr.h.mean()), running_end=float(tr.running.mean()))


def c_table(seeds: int, out_csv):
    s0 = json.loads(CALIB_FILE.read_text())["S0_service_median_s"]
    # C2 seed convention (sweep.py): 1000 * (scenario index + 1) + i -> these are the test seeds
    jobs = [(scen, 1000 * (si + 1) + i, name, s0) for si, scen in enumerate(ALL) for i in range(seeds)
            for name in CTRLS]
    print(f"{len(jobs)} episodes, S0 = {s0:.4f} s")
    with Pool() as pool:
        rows = pool.map(_c_job, jobs, chunksize=4)
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["s0", "c2"])
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--out", default=str(ROOT / "results" / "C2" / "capacity_C.csv"))
    a = ap.parse_args()
    if a.what == "s0":
        measure_s0()
    else:
        c_table(a.seeds, a.out)


if __name__ == "__main__":
    main()
