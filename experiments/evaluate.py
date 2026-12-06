"""Phase D: evaluate controllers (learned or fixed) in the simulator, docs/mdp.md section 6.

Every controller runs through the same code: protocol E (B0 until t_on, metrics on [t_on, T)) or P.
Seed sets (common.py): --split val (300000+, hyperparameter choice) or test (C2 seeds, paper numbers).

  python experiments/evaluate.py --model results/models/cql_a1_s0.d3 --name CQL_a1_s0 --split val
  python experiments/evaluate.py --fixed 0.7 0.5 LIFO --name B4 --split test --protocols E P
  python experiments/evaluate.py --aimd --name B2 --split test
  python experiments/evaluate.py --two-phase 0.5 20 --name TP_0.5x20 --split val

Columns: G, G_frac, M, recovery_time, healthy_at_end, rejection_rate, C (capacity index), ...
"""
from __future__ import annotations

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

from common import CALIB_FILE, ROOT, escape_t_on, make_controller, mu0, scenario, service, test_seed, val_seed
from controllers import Delayed
from metrics import attempt_table, capacity_C, episode_metrics
from sim.engine import Simulator

ALL = ["S1", "S2", "S3", "S4", "S6", "S5", "S7"]
N_SEEDS = {"val": 10, "test": 20}

_ALGO = {}


def _controller(kind, arg, mu, S0):
    if kind == "model":
        import d3rlpy
        import torch
        from controllers.rl import LearnedPolicy
        torch.set_num_threads(1)
        if arg not in _ALGO:                       # one load per worker process
            _ALGO[arg] = d3rlpy.load_learnable(arg, device="cpu")
        return LearnedPolicy(_ALGO[arg], S0)
    if kind == "fixed":
        l, th, p = arg
        return make_controller({"kind": "fixed", "lam_mult": l, "theta_mult": th, "policy": p})
    if kind == "aimd":
        return make_controller({"kind": "aimd"})
    if kind == "two_phase":
        from two_phase import TwoPhase
        return TwoPhase(arg[0], arg[1], mu)
    raise ValueError(kind)


def job(args):
    kind, arg, name, scen, seed, proto, S0 = args
    mu, sc, svc = mu0(), scenario(scen), service()
    ctrl = _controller(kind, arg, mu, S0)
    ton = None
    if proto == "E":
        ton = escape_t_on(sc, svc, mu, seed)[0]
        ctrl = Delayed(ctrl, ton)
    r = Simulator(sc, svc, mu, ctrl, seed).run(bucket_s=1.0)
    att = attempt_table(r.log)
    if ton is None:
        m = episode_metrics(r.log, sc.T, mu, sc.client.timeout, sc.trigger[1] if sc.trigger else None, att=att)
    else:
        m = episode_metrics(r.log, sc.T, mu, sc.client.timeout, ton, t_from=ton, att=att)
    tr = r.trace
    after = tr[tr.t > (ton or 0.0)]
    acts = after[["next_lam", "next_theta", "next_policy"]].astype(str).agg("|".join, axis=1)
    end = tr[tr.t >= sc.T - 30]
    return {"controller": name, "scenario": scen, "seed": seed, "protocol": proto, "t_on": ton or 0.0, **m,
            "C": capacity_C(r.log, sc.T, S0, att=att), "h_end": float(end.h.mean()),
            "n_distinct_actions": int(acts.nunique())}


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--model")
    g.add_argument("--fixed", nargs=3, metavar=("LAM", "THETA", "POLICY"))
    g.add_argument("--aimd", action="store_true")
    g.add_argument("--two-phase", nargs=2, type=float, metavar=("LAM1", "HOLD"))
    ap.add_argument("--name", required=True)
    ap.add_argument("--split", choices=["val", "test"], required=True)
    ap.add_argument("--seeds", type=int, default=None, help="default: 10 (val) / 20 (test)")
    ap.add_argument("--scenarios", nargs="+", default=None, help="default: train scenarios (val) / all (test)")
    ap.add_argument("--protocols", nargs="+", default=["E"])
    ap.add_argument("--procs", type=int, default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    S0 = json.loads(CALIB_FILE.read_text())["S0_service_median_s"]
    if a.model:
        kind, arg = "model", a.model
    elif a.fixed:
        f = lambda x: float(x)
        kind, arg = "fixed", (f(a.fixed[0]), f(a.fixed[1]), a.fixed[2])
    elif a.aimd:
        kind, arg = "aimd", None
    else:
        kind, arg = "two_phase", (a.two_phase[0], a.two_phase[1])
    scen = a.scenarios or ([s for s in ALL if s != "S5"] if a.split == "val" else ALL)
    n = a.seeds or N_SEEDS[a.split]
    sfun = val_seed if a.split == "val" else test_seed
    jobs = [(kind, arg, a.name, s, sfun(s, i), p, S0) for s in scen for i in range(n) for p in a.protocols]
    with Pool(a.procs) as pool:
        rows = pool.map(job, jobs, chunksize=2)
    df = pd.DataFrame(rows)
    out = Path(a.out or ROOT / "results" / "D" / f"eval_{a.split}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, mode="a", header=not out.exists(), index=False)
    for (p, s), d in df.groupby(["protocol", "scenario"], sort=False):
        print(f"{a.name} {p} {s}: G_frac {d.G_frac.mean():.3f} ± {d.G_frac.std():.3f}  "
              f"healthy {d.healthy_at_end.mean():.2f}  C {d.C.median():.2f}")


if __name__ == "__main__":
    main()
