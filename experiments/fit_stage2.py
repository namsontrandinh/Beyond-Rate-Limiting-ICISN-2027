"""Stage 2 of simulator calibration (heap 256m, the heap the paper's simulator uses).

Stage 1 (fit_loadcurve.py) only matched the load curve on a 50-RPS grid. The slow-drain regime
(PC: 160 RPS, stall 20 s -> zero goodput for ~280-360 s) showed that the overload throughput
(PC: ~172 req/s) has to be matched to within a few %, so stage 2 fits, in this order:

  2a  static  : cpu_work, gc_base, gc_beta  -> thru(270) = 270 (stable), thru(300), thru(400) ~ 174, 172
  2b  dynamic : tau_up, tau_down (GC filter) on the best 2a candidates
                -> zero-goodput seconds after a stall at 160 RPS (stall 5 / 10 / 20 s),
                   recovery at 160 RPS stall 1 s, stuck at 190 RPS stall 1 s.

Targets: results/pc_dynamic_targets_256m.csv (from the PC series, 02/12).
Everything here is per-run and picklable so it can go through multiprocessing.Pool.
"""
from __future__ import annotations

import dataclasses

import numpy as np

from common import Fixed, Simulator, service
from metrics import attempt_table, bin_series
from sim.config import ClientConfig, Scenario
from sim_loadcurve import one as loadpoint

STATIC_TARGETS = {270: 270.0, 300: 174.6, 400: 172.1}       # PC load test, 256m (thru per s)
# PC zero-goodput seconds after the stall starts (256m, 160 RPS); 20 s: median of 3 reps (284, 352, 356)
DYN_TARGETS = {5: 76.0, 10: 88.0, 20: 352.0}


def svc_with(p: dict):
    return dataclasses.replace(service(), heap_mb=256.0, **p)


def static_loss(p: dict) -> dict:
    out = dict(p)
    err = []
    for rps, tgt in STATIC_TARGETS.items():
        r = loadpoint((256, rps, 1000, p))
        out[f"thru{rps}"] = r["thru_ps"]
        err.append(((r["thru_ps"] - tgt) / rps) ** 2)
    out["static_loss"] = float(np.mean(err))
    return out


def stall_run(p: dict, rps: float, stall: float, T: float, seed: int = 1) -> dict:
    """Absolute-RPS Poisson load (mu0 = 1), client withholds requests for `stall` s from t = 60,
    then sends them at once (Huang's trigger); no retries, d = 1 s (goodput only), like the PC."""
    sc = Scenario(name=f"st{rps:g}_{stall:g}", T=T, trigger=[60.0, 60.0 + stall], stall=[60.0, 60.0 + stall],
                  segments=[[0.0, T, float(rps)]], client=ClientConfig(1.0, 0, [0.0]))
    r = Simulator(sc, svc_with(p), 1.0, Fixed(), seed).run(bucket_s=1.0)
    s = bin_series(attempt_table(r.log), T, 1.0, 1.0)
    after = s[s["t"] >= 60.0]
    tail = s[s["t"] >= T - 30]
    return dict(zero_gp_s=int((after["goodput"] == 0).sum()),
                recovered=bool(tail["goodput"].sum() >= 0.9 * tail["arr_orig"].sum()))


def dynamic_loss(p: dict) -> dict:
    out = dict(p)
    err = []
    for stall, tgt in DYN_TARGETS.items():
        T = 600.0 if stall >= 20 else 300.0
        r = stall_run(p, 160, stall, T)
        out[f"zero_gp_{stall:g}"] = r["zero_gp_s"]
        err.append(np.log((r["zero_gp_s"] + 10) / (tgt + 10)) ** 2)     # relative error, +10 s floor
    r1 = stall_run(p, 160, 1, 300.0)
    r2 = stall_run(p, 190, 1, 300.0)
    out["rec_160_1"], out["stuck_190_1"] = r1["recovered"], not r2["recovered"]
    pen = (0 if r1["recovered"] else 1.0) + (0 if not r2["recovered"] else 1.0)
    out["dyn_loss"] = float(np.mean(err)) + pen
    return out


def spontaneous(args) -> dict:
    """(params, rps, seed): 600 s of constant load, no trigger -> did it collapse on its own?"""
    p, rps, seed = args
    sc = Scenario(name=f"flat{rps:g}", T=600.0, trigger=[60.0, 60.0],
                  segments=[[0.0, 600.0, float(rps)]], client=ClientConfig(1.0, 0, [0.0]))
    r = Simulator(sc, svc_with(p), 1.0, Fixed(), seed).run(bucket_s=1.0)
    s = bin_series(attempt_table(r.log), 600.0, 1.0, 1.0)
    zero = s.loc[s["goodput"] == 0, "t"]
    tail = s[s["t"] >= 570]
    return dict(rps=rps, seed=seed, collapsed=bool(tail["goodput"].sum() < 0.5 * tail["arr_orig"].sum()),
                first_zero_gp_s=float(zero.min()) if len(zero) else None)
