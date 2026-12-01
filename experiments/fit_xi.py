"""Fit the xi-model parameters to phase A JVM runs (random search) - criterion (d) of handoff 4.2.

  python experiments/fit_xi.py RUN_DIR [RUN_DIR ...] --samples 300 [--out results/fit_xi.csv]

Loss per run (time window [-20 s, +after] around the trigger), averaged over runs and 2 seeds:
  mean squared difference of log10(1 + backlog)  +  mean squared relative error of completions/s
Plus a penalty if the run's outcome (stuck / recovered, from summary_phaseA.csv `huang_success`
and the backlog slope) differs from the simulator's (backlog at the end > 10x pre-trigger level).
Searched: cpu_work, gc_base, gc_beta, tau_up, tau_down (others from --service). The top rows
are printed; copy the chosen row into scenarios/service.yaml BY HAND and re-run calibrate.py.
"""
from __future__ import annotations

import argparse
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from common import ROOT
from compare_sim_jvm import read_params, sim_series
from sim.config import ServiceConfig, load_service

RANGES = {"cpu_work": (0.002, 0.008), "gc_base": (0.2, 1.5), "gc_beta": (0.1, 2.0),
          "tau_up": (0.5, 10.0), "tau_down": (2.0, 60.0)}


def load_run(run: Path, after: float):
    p = read_params(run)
    js = pd.read_csv(run / "series.csv")
    summ = pd.read_csv(run.parent / "summary_phaseA.csv").set_index("run").loc[run.name]
    x = js["sec"] + 0.5 - float(summ["trigger_start_s"])
    j = pd.DataFrame({"x": np.round(x).astype(int), "completions": js["completions"],
                      "backlog": js["in_system"]})
    j = j[(j["x"] >= -20) & (j["x"] <= after)]
    stuck = (not bool(summ.get("huang_success", True))) and float(summ.get("end_queue_slope_ps", 0)) >= 0
    return {"rps": int(p["rps"]), "trig_s": int(p["trigger_ms"]) / 1000,
            "heap_mb": float(p["heap"].rstrip("mM")), "jvm": j, "stuck": stuck}


def loss(args):
    params, runs, base, after = args
    svc = ServiceConfig(**{**base, **params})
    total = 0.0
    for r in runs:
        for seed in (0, 1):
            s = sim_series(r["rps"], r["trig_s"], r["heap_mb"], after, svc, seed)
            s["x"] = np.round(s["x"]).astype(int)
            m = r["jvm"].merge(s, on="x", suffixes=("_j", "_s"))
            lb = (np.log10(1 + m["backlog_j"]) - np.log10(1 + m["backlog_s"])) ** 2
            lc = ((m["completions_j"] - m["completions_s"]) / max(r["rps"], 1)) ** 2
            pre = m.loc[m["x"] < 0, "backlog_s"].mean()
            sim_stuck = m["backlog_s"].iloc[-5:].mean() > 10 * max(pre, 1)
            total += lb.mean() + lc.mean() + (1.0 if sim_stuck != r["stuck"] else 0.0)
    return {**params, "loss": total / (2 * len(runs))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--samples", type=int, default=300)
    ap.add_argument("--after", type=float, default=120.0)
    ap.add_argument("--service", default=str(ROOT / "scenarios" / "service.yaml"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "results" / "fit_xi.csv"))
    a = ap.parse_args()
    base = vars(load_service(a.service))
    runs = [load_run(Path(r), a.after) for r in a.runs]
    rng = np.random.default_rng(a.seed)
    cand = [{k: float(rng.uniform(*v)) for k, v in RANGES.items()} for _ in range(a.samples)]
    cand.append({k: base[k] for k in RANGES})          # current parameters as reference
    with Pool() as pool:
        res = pd.DataFrame(pool.map(loss, [(c, runs, base, a.after) for c in cand], chunksize=2))
    res = res.sort_values("loss")
    res.to_csv(a.out, index=False)
    cur = res[np.isclose(res["cpu_work"], base["cpu_work"]) & np.isclose(res["gc_beta"], base["gc_beta"])]
    print("current parameters loss:", round(float(cur["loss"].iloc[0]), 4) if len(cur) else "n/a")
    print(res.head(8).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
