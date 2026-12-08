"""Decision 50: sensitivity of the meta label. Only the LABEL is recomputed; runs are the existing ones:
  * simulator: protocol E, NoControl (B0), RateOnly (lam 0.3 mu0), BestFixed (lam 0.7, theta d/2, LIFO), 7 scenarios x
    20 test seeds - the same deterministic episodes as sweep C2 (re-simulated only because the sweep kept no per-second
    series; t_on stays the one of the paper label, so the trajectories are exactly those of the paper);
  * JVM: E3 (S1-like, ctl_on 90) and E4 (S4 client, ctl_on 120) logs, B0 / lambda-only / BestFixed runs.
Grid: kappa in {0.3, 0.5, 0.7} x delta in {2, 5, 10} s x T_m in {5, 10, 20} s, T_m a multiple of delta, eta = 1.
Per combination: NoControl runs labelled stuck (meta = 1 somewhere after the trigger; and still stuck at the end),
RateOnly runs that escape, BestFixed runs that escape and their median escape time (from t_on).

  python experiments/muc50_label_sensitivity.py [--jvm-e3 DIR] [--jvm-e4 DIR]
      -> results/phaseD/muc50_label_sensitivity.csv (+ muc50_series.npz cache of the per-second series)
"""
from __future__ import annotations

import argparse
import itertools
import math
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from common import ROOT, escape_t_on, make_controller, mu0, scenario, service, test_seed
from controllers import Delayed
from metrics import attempt_table, bin_series, load_log
from metrics.core import LabelParams, _recovery, meta_series
from sim.engine import Simulator

ALL = ["S1", "S2", "S3", "S4", "S6", "S5", "S7"]
SIM = {"NoControl": None, "RateOnly": (0.3, math.inf, "FIFO"), "BestFixed": (0.7, 0.5, "LIFO")}
GRID = [(k, dl, tm) for k, dl, tm in itertools.product((0.3, 0.5, 0.7), (2.0, 5.0, 10.0), (5.0, 10.0, 20.0))
        if abs(tm / dl - round(tm / dl)) < 1e-9]


def sim_job(args):
    name, scen, seed = args
    mu, sc, svc = mu0(), scenario(scen), service()
    ton = escape_t_on(sc, svc, mu, seed)[0]
    spec = SIM[name]
    inner = make_controller({"kind": "fixed", "lam_mult": math.inf, "theta_mult": math.inf, "policy": "FIFO"}
                            if spec is None else {"kind": "fixed", "lam_mult": spec[0], "theta_mult": spec[1],
                                                  "policy": spec[2]})
    r = Simulator(sc, svc, mu, Delayed(inner, ton), seed).run(bucket_s=1.0)
    s = bin_series(attempt_table(r.log), sc.T, sc.client.timeout, 1.0)
    trig = sc.trigger[0] if sc.trigger else 0.0
    return dict(src="sim", cfg=name, scenario=scen, seed=seed, t_on=ton, trig=trig, mu0=mu, T=sc.T,
                arr=s.arr_orig.to_numpy(np.int32), gp=s.goodput.to_numpy(np.int32))


def jvm_runs(d: Path, prefix: str, mu: float = 262.0):
    out = []
    for r in sorted(d.glob(f"{prefix}_*")):
        cfg = r.name.split("_")[1]
        cfg = {"B0": "NoControl", "B4": "BestFixed", "lam0.3": "RateOnly"}.get(cfg)
        if cfg is None:
            continue
        p = dict(l.split("=", 1) for l in (r / "params.txt").read_text().splitlines() if "=" in l)
        T, dd = float(p["T"]), float(p["d"])
        s = bin_series(attempt_table(load_log(r / "events.csv")), T, dd, 1.0)
        out.append(dict(src=f"jvm_{prefix}", cfg=cfg, scenario="S1" if prefix == "e3" else "S4", seed=int(p["seed"]),
                        t_on=float(p["ctl_on"]), trig=float(p.get("trig_start", 60)), mu0=mu, T=T,
                        arr=s.arr_orig.to_numpy(np.int32), gp=s.goodput.to_numpy(np.int32)))
    return out


def label(ep, kappa, delta, T_m):
    p = LabelParams(kappa=kappa, eta=1.0, delta=delta, T_m=T_m)
    k = int(round(delta))
    n = len(ep["arr"]) // k
    s = pd.DataFrame({"arr_orig": ep["arr"][:n * k].reshape(n, k).sum(1), "goodput": ep["gp"][:n * k].reshape(n, k).sum(1)})
    meta = meta_series(s, ep["mu0"], p).astype(bool)
    grid = np.arange(n) * delta
    rec = _recovery(meta, grid, ep["t_on"], delta)
    return dict(stuck_any=bool(meta[grid >= ep["trig"]].any()), stuck_end=bool(meta[-1]),
                escaped=bool(not math.isinf(rec)), escape_time=rec)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=None)
    ap.add_argument("--jvm-e3", default=None, help="dir with e3_* runs (events.csv, params.txt)")
    ap.add_argument("--jvm-e4", default=None, help="dir with e4_* runs")
    a = ap.parse_args()
    out = ROOT / "results/phaseD"; out.mkdir(exist_ok=True)
    cache = out / "muc50_series.npz"
    if cache.exists():
        eps = list(np.load(cache, allow_pickle=True)["eps"])
    else:
        jobs = [(n, s, test_seed(s, i)) for n in SIM for s in ALL for i in range(20)]
        with Pool(a.procs) as pool:
            eps = pool.map(sim_job, jobs, chunksize=4)
        np.savez_compressed(cache, eps=np.array(eps, dtype=object))
    if a.jvm_e3:
        eps += jvm_runs(Path(a.jvm_e3), "e3")
    if a.jvm_e4:
        eps += jvm_runs(Path(a.jvm_e4), "e4")
    rows = []
    for kappa, delta, T_m in GRID:
        lab = [dict(src=e["src"], cfg=e["cfg"], scenario=e["scenario"], **label(e, kappa, delta, T_m)) for e in eps]
        df = pd.DataFrame(lab)
        for src, d in df.groupby("src"):
            nc, ro, bf = (d[d.cfg == c] for c in ("NoControl", "RateOnly", "BestFixed"))
            rows.append(dict(kappa=kappa, delta=delta, T_m=T_m, src=src,
                             NoControl_stuck_any=f"{nc.stuck_any.sum()}/{len(nc)}",
                             NoControl_stuck_end=f"{nc.stuck_end.sum()}/{len(nc)}",
                             RateOnly_escaped=f"{ro.escaped.sum()}/{len(ro)}" if len(ro) else "",
                             BestFixed_escaped=f"{bf.escaped.sum()}/{len(bf)}" if len(bf) else "",
                             BestFixed_escape_median_s=float(bf.escape_time.median()) if len(bf) else float("nan"),
                             BestFixed_escape_max_s=float(bf.escape_time.max()) if len(bf) else float("nan"),
                             paper_setting=(kappa, delta, T_m) == (0.5, 5.0, 10.0)))
    res = pd.DataFrame(rows)
    res.to_csv(out / "muc50_label_sensitivity.csv", index=False)
    print(res.to_string(index=False))


if __name__ == "__main__":
    main()
