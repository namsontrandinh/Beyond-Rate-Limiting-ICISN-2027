"""Decision 54 (checks after the advisor's review; existing data, no new result changed).

  54.1  Is an "escape" a real recovery of goodput?  The label counts a 5-s bin as bad iff
        (i) lambda_orig <= eta*mu0 AND (ii) goodput < kappa*lambda_orig. For every run counted as escaped
        (protocol E), from the escape time to the end: bins where (i) fails (overload input), bins where (ii)
        still holds (goodput below kappa*lambda_orig), and whether the run still escapes when condition (i)
        is removed from the label (eta = inf). Simulator: fixed lambda 0.5 mu0, AIMD, BestFixed, DropOrig,
        CQL (3 training seeds), 7 scenarios x 20 test seeds (the same deterministic episodes as the paper,
        re-simulated only to keep per-second series); JVM: E3, E4 (and E5 AIMD).
  54.2  Training-seed-aware tests of CQL vs BestFixed: hierarchical bootstrap (training seed, then test seed;
        10,000 resamples, seed 54) of the normalized score and of the paired difference; paired one-sided
        Wilcoxon signed-rank per scenario (CQL mean over 3 training seeds vs BestFixed on the same test
        seed, G), Holm over the 6 training scenarios, both directions.
  54.3  C in Slow with Slow's own healthy service time: S0_Slow measured like S0 (flat 0.70 mu0, no trigger,
        5 seeds, sleep 140 ms), then C_Slow = C_old * S0 / S0_Slow for the controllers of the C table.

  python experiments/muc54_checks.py --part 1 --jvm-e3 DIR --jvm-e4 DIR [--jvm-e5 DIR]
  python experiments/muc54_checks.py --part 2
  python experiments/muc54_checks.py --part 3
  -> results/phaseD/muc54_*.csv
"""
from __future__ import annotations

import argparse
import json
import math
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from common import CALIB_FILE, ROOT, escape_t_on, make_controller, mu0, scenario, service, test_seed
from controllers import Delayed
from metrics import attempt_table, bin_series, load_log
from metrics.core import LabelParams, _recovery, meta_series
from sim.config import Scenario
from sim.engine import Simulator

OUT = ROOT / "results/phaseD"
ALL = ["S1", "S2", "S3", "S4", "S6", "S5", "S7"]
TRAIN = ["S1", "S2", "S3", "S4", "S6", "S7"]
SIM = {"Fixed_lam0.5": ("fixed", (0.5, math.inf, "FIFO")), "AIMD": ("aimd", None),
       "BestFixed": ("fixed", (0.7, 0.5, "LIFO")), "DropOrig": ("fixed", (0.7, 1.0, "ORIG")),
       **{f"CQL_s{s}": ("model", s) for s in range(3)}}


# ------------------------------------------------------------------ 54.1
def _ctl(kind, arg, mu, S0):
    if kind == "fixed":
        return make_controller({"kind": "fixed", "lam_mult": arg[0], "theta_mult": arg[1], "policy": arg[2]})
    if kind == "aimd":
        return make_controller({"kind": "aimd"})
    import muc48_detail as M
    k, a = M.CTRL[f"CQL_s{arg}"]
    return M._controller(k, a, mu, S0)


def sim_job(args):
    name, scen, seed, S0 = args
    mu, sc, svc = mu0(), scenario(scen), service()
    ton = escape_t_on(sc, svc, mu, seed)[0]
    kind, arg = SIM[name]
    r = Simulator(sc, svc, mu, Delayed(_ctl(kind, arg, mu, S0), ton), seed).run(bucket_s=1.0)
    s = bin_series(attempt_table(r.log), sc.T, sc.client.timeout, 1.0)
    return dict(src="sim", cfg=name, scenario=scen, seed=seed, t_on=ton, mu0=mu, T=sc.T,
                arr=s.arr_orig.to_numpy(np.int32), gp=s.goodput.to_numpy(np.int32))


def jvm_series(d, prefix, mu=262.0):
    out = []
    for r in sorted(Path(d).glob(f"{prefix}_*")):
        if not (r / "events.csv").exists():
            continue
        p = dict(l.split("=", 1) for l in (r / "params.txt").read_text().splitlines() if "=" in l)
        T, dd = float(p["T"]), float(p["d"])
        s = bin_series(attempt_table(load_log(r / "events.csv")), T, dd, 1.0)
        out.append(dict(src=f"jvm_{prefix}", cfg=r.name[len(prefix) + 1:].rsplit("_s", 1)[0],
                        scenario="S4" if prefix == "e4" else "S1", seed=int(p["seed"]), t_on=float(p["ctl_on"]),
                        mu0=mu, T=T, arr=s.arr_orig.to_numpy(np.int32), gp=s.goodput.to_numpy(np.int32)))
    return out


def check_escape(e, p=LabelParams()):
    k = int(round(p.delta)); n = len(e["arr"]) // k
    lam = e["arr"][:n * k].reshape(n, k).sum(1) / p.delta
    gp = e["gp"][:n * k].reshape(n, k).sum(1) / p.delta
    s = pd.DataFrame({"arr_orig": lam * p.delta, "goodput": gp * p.delta})
    grid = np.arange(n) * p.delta
    meta = meta_series(s, e["mu0"], p).astype(bool)
    rec = _recovery(meta, grid, e["t_on"], p.delta)
    meta_noi = meta_series(s, e["mu0"], LabelParams(kappa=p.kappa, eta=math.inf, delta=p.delta, T_m=p.T_m)).astype(bool)
    rec_noi = _recovery(meta_noi, grid, e["t_on"], p.delta)
    row = dict(src=e["src"], cfg=e["cfg"], scenario=e["scenario"], seed=e["seed"], t_on=e["t_on"],
               escaped=bool(np.isfinite(rec)), escape_time=rec, escaped_without_cond_i=bool(np.isfinite(rec_noi)),
               escape_time_without_cond_i=rec_noi)
    if np.isfinite(rec):
        # bins [t_esc - T_m, T): the window that ends the stuck run and everything after it
        t_esc = e["t_on"] + rec
        sel = grid >= t_esc - p.T_m - 1e-9
        i_fail = lam[sel] > p.eta * e["mu0"]
        ii_hold = gp[sel] < p.kappa * lam[sel]
        after = grid >= t_esc - 1e-9
        row.update(n_bins=int(sel.sum()), bins_cond_i_fails=int(i_fail.sum()),
                   bins_cond_ii_holds=int(ii_hold.sum()),
                   bins_only_i_breaks=int((i_fail & ii_hold).sum()),
                   gp_over_lam_min_after=float((gp[after] / np.maximum(lam[after], 1e-9)).min()),
                   reason="(ii) goodput recovered" if np.isfinite(rec_noi) else "(i) overload input only")
    return row


def part1(a):
    S0 = json.loads(CALIB_FILE.read_text())["S0_service_median_s"]
    cache = OUT / "muc54_series.npz"
    if cache.exists():
        eps = list(np.load(cache, allow_pickle=True)["eps"])
    else:
        jobs = [(n, s, test_seed(s, i), S0) for n in SIM for s in ALL for i in range(20)]
        with Pool(a.procs) as pool:
            eps = pool.map(sim_job, jobs, chunksize=4)
        np.savez_compressed(cache, eps=np.array(eps, dtype=object))
    for d, pre in ((a.jvm_e3, "e3"), (a.jvm_e4, "e4"), (a.jvm_e5, "e5")):
        if d:
            eps += jvm_series(d, pre)
    df = pd.DataFrame([check_escape(e) for e in eps])
    df.to_csv(OUT / "muc54_1_escape_reason_runs.csv", index=False)
    esc = df[df.escaped]
    t = esc.groupby(["src", "cfg"]).agg(escaped_runs=("seed", "size"),
                                         reason_ii=("reason", lambda x: (x == "(ii) goodput recovered").sum()),
                                         reason_i_only=("reason", lambda x: (x == "(i) overload input only").sum()),
                                         still_escape_without_i=("escaped_without_cond_i", "sum"),
                                         runs_with_bins_i_fails=("bins_cond_i_fails", lambda x: (x > 0).sum()),
                                         bins_i_fails=("bins_cond_i_fails", "sum"),
                                         bins_only_i_breaks=("bins_only_i_breaks", "sum")).reset_index()
    t.to_csv(OUT / "muc54_1_escape_reason.csv", index=False)
    pd.set_option("display.width", 250)
    print(t.to_string(index=False))
    # consistency: escapes of the re-simulated runs vs the published tables
    E = pd.read_csv(ROOT / "results/sweep_C2_E.csv")
    ref = {"Fixed_lam0.5": "lam0.5_thinf_FIFO", "AIMD": "B2_AIMD", "BestFixed": "lam0.7_th0.5_LIFO",
           "DropOrig": "lam0.7_th1_ORIG"}
    sim = df[df.src == "sim"]
    for c, cfg in ref.items():
        x = sim[sim.cfg == c].merge(E[E.config == cfg][["scenario", "seed", "recovered"]], on=["scenario", "seed"])
        print(f"{c}: escapes agree with sweep C2 in {(x.escaped == x.recovered).sum()}/{len(x)} runs")


# ------------------------------------------------------------------ 54.2
def part2(a):
    from scipy.stats import wilcoxon
    runs = pd.read_csv(OUT / "muc48_2_runs_scores.csv")
    cql = runs[runs.controller == "CQL"]; b4 = runs[runs.controller == "B4"]
    rng = np.random.default_rng(54)
    B = 10000
    seeds = {s: sorted(b4[b4.scenario == s].seed.unique()) for s in TRAIN}
    C = {s: cql[cql.scenario == s].pivot(index="seed", columns="train_seed", values="score").loc[seeds[s]].to_numpy()
         for s in TRAIN}                                  # 20 test seeds x 3 training seeds
    Bv = {s: b4[b4.scenario == s].set_index("seed").score.loc[seeds[s]].to_numpy() for s in TRAIN}
    bc = {s: np.empty(B) for s in TRAIN}; bd = {s: np.empty(B) for s in TRAIN}
    for i in range(B):
        ts = rng.integers(0, 3, 3)
        for s in TRAIN:
            idx = rng.integers(0, 20, (3, 20))           # test seeds resampled inside each training seed
            c = np.mean([C[s][idx[j], ts[j]].mean() for j in range(3)])
            b = np.mean([Bv[s][idx[j]].mean() for j in range(3)])
            bc[s][i], bd[s][i] = c, c - b
    q = lambda x: (np.percentile(x, 2.5), np.percentile(x, 97.5))
    rows = []
    for s in TRAIN + ["mean_6train"]:
        xc = np.mean([bc[k] for k in TRAIN], 0) if s == "mean_6train" else bc[s]
        xd = np.mean([bd[k] for k in TRAIN], 0) if s == "mean_6train" else bd[s]
        pc = np.mean([C[k].mean() for k in TRAIN]) if s == "mean_6train" else C[s].mean()
        pdiff = pc - (np.mean([Bv[k].mean() for k in TRAIN]) if s == "mean_6train" else Bv[s].mean())
        rows.append(dict(scope=s, CQL_score=pc, CQL_lo=q(xc)[0], CQL_hi=q(xc)[1],
                         diff_CQL_minus_BestFixed=pdiff, diff_lo=q(xd)[0], diff_hi=q(xd)[1]))
    hb = pd.DataFrame(rows)
    hb.to_csv(OUT / "muc54_2_hier_bootstrap.csv", index=False)
    print(hb.round(2).to_string(index=False))
    # paired Wilcoxon on G
    ev = pd.read_csv(ROOT / "results/D/eval_test.csv"); ev = ev[(ev.protocol == "E") & ev.controller.str.startswith("cql_a0.5")]
    E = pd.read_csv(ROOT / "results/sweep_C2_E.csv"); E = E[E.config == "lam0.7_th0.5_LIFO"]
    rows = []
    for s in TRAIN:
        c = ev[ev.scenario == s].groupby("seed").G.mean()
        b = E[E.scenario == s].set_index("seed").G.loc[c.index]
        for alt in ("greater", "less"):
            st = wilcoxon(c.to_numpy(), b.to_numpy(), alternative=alt)
            rows.append(dict(scenario=s, alternative=f"CQL {'>' if alt == 'greater' else '<'} BestFixed",
                             n=len(c), median_diff_G=float(np.median(c - b)), W=st.statistic, p=st.pvalue))
    w = pd.DataFrame(rows)
    for alt, g in w.groupby("alternative"):
        order = g.p.sort_values().index
        m = len(order); adj, run = {}, 0.0
        for k, i in enumerate(order):
            run = max(run, min(1.0, (m - k) * w.loc[i, "p"])); adj[i] = run
        w.loc[list(adj), "p_holm"] = pd.Series(adj)
    w["significant"] = w.p_holm < 0.05
    w.to_csv(OUT / "muc54_2_wilcoxon_paired.csv", index=False)
    print(w.round(4).to_string(index=False))


# ------------------------------------------------------------------ 54.3
def _s0_slow(seed):
    mu = mu0(); base = scenario("S3")
    sc = Scenario(name="flat_rho0_slow", T=300.0, segments=[[0.0, 300.0, 0.70]], client=base.client,
                  service_overrides=dict(base.service_overrides))
    r = Simulator(sc, service(), mu, make_controller({"kind": "fixed"}), seed).run(bucket_s=1.0)
    att = attempt_table(r.log)
    c = att[(att.t_complete >= 30.0) & (att.t_complete < 300.0)]
    return (c.t_complete - c.t_start).to_numpy()


def part3(a):
    cal = json.loads(CALIB_FILE.read_text()); S0 = cal["S0_service_median_s"]
    seeds = [900001, 900002, 900003, 900004, 900005]       # same seeds as S0
    with Pool(a.procs) as pool:
        out = pool.map(_s0_slow, seeds)
    s0s = float(np.median(np.concatenate(out)))
    c = pd.read_csv(ROOT / "results/C2/capacity_C.csv")
    c = c[c.scenario == "S3"].copy()
    c["C_old"] = c.C
    c["C_slow"] = c.C * S0 / s0s
    t = c.groupby("controller").agg(n=("seed", "size"), C_old_median=("C_old", "median"),
                                    C_slow_median=("C_slow", "median"), C_slow_min=("C_slow", "min"),
                                    C_slow_max=("C_slow", "max")).reset_index()
    t.insert(0, "S0_slow_s", s0s); t.insert(0, "S0_s", S0)
    t.to_csv(OUT / "muc54_3_C_slow.csv", index=False)
    print(f"S0 = {S0:.4f} s, S0_Slow = {s0s:.4f} s (per seed {[round(float(np.median(o)), 4) for o in out]})")
    print(t.round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", type=int, required=True)
    ap.add_argument("--procs", type=int, default=None)
    ap.add_argument("--jvm-e3"); ap.add_argument("--jvm-e4"); ap.add_argument("--jvm-e5")
    a = ap.parse_args()
    {1: part1, 2: part2, 3: part3}[a.part](a)


if __name__ == "__main__":
    main()
