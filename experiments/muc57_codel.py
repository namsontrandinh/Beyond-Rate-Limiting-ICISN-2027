"""Decision 57: baseline adaptive LIFO + CoDel (Maurer, CACM 2015) in the simulator.

controllers.AdaptiveLIFOCoDel: no rate limit; congested iff the queue was not empty during the last N s ->
max queue age M and LIFO, else max age N and FIFO; checked every 0.1 s.

  --stage val   9 configs (M in {d/10, d/4, d/2}) x (N in {0.5, 1, 2} d) x 6 training scenarios x 10 validation
                seeds, protocol E; choice = highest mean G over the 6 training scenarios (same rule as BestFixed)
                -> results/phaseC/muc57_val.csv, muc57_val_table.csv
  --stage test  chosen config x 7 scenarios x 20 test seeds, protocols E and P; metrics G, G_frac, escape,
                C (last 30 s), p99 of completed attempts, drop rate, share of time congested
                -> results/phaseC/muc57_test.csv; comparison with BestFixed -> muc57_vs_bestfixed.csv
  --stage check regression: the simulator change (queue-empty tracking) must leave old results unchanged

  python experiments/muc57_codel.py --stage check
  python experiments/muc57_codel.py --stage val
  python experiments/muc57_codel.py --stage test
  python experiments/muc57_codel.py --stage directional   # one-sided tests, effect sizes
"""
from __future__ import annotations

import argparse
import json
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, wilcoxon

from common import CALIB_FILE, ROOT, escape_t_on, mu0, run_episode, scenario, service, test_seed, val_seed
from controllers import AdaptiveLIFOCoDel, Delayed
from metrics import attempt_table, capacity_C, episode_metrics
from sim.engine import Simulator

OUT = ROOT / "results/phaseC"
ALL = ["S1", "S2", "S3", "S4", "S6", "S5", "S7"]
TRAIN = ["S1", "S2", "S3", "S4", "S6", "S7"]
GRID = [(M, N) for M in (0.1, 0.25, 0.5) for N in (0.5, 1.0, 2.0)]


def episode(args):
    scen, seed, M, N, proto, S0 = args
    mu, sc, svc = mu0(), scenario(scen), service()
    ctl = AdaptiveLIFOCoDel(M, N)
    ton = None
    if proto == "E":
        ton = escape_t_on(sc, svc, mu, seed)[0]
        ctl = Delayed(ctl, ton, interval=ctl.interval)
    r = Simulator(sc, svc, mu, ctl, seed).run(bucket_s=1.0)
    att = attempt_table(r.log)
    d = sc.client.timeout
    if proto == "E":
        m = episode_metrics(r.log, sc.T, mu, d, ton, t_from=ton, att=att)
        t0 = ton
    else:
        te = sc.trigger[1] if sc.trigger else None
        m = episode_metrics(r.log, sc.T, mu, d, te, att=att)
        t0 = 0.0
    c = att[(att.t_complete >= t0) & (att.t_complete < sc.T)].r.to_numpy()
    tr = r.trace[(r.trace.t >= t0) & (r.trace.t < sc.T)]
    cong = float((tr.next_policy == "LIFO").mean()) if len(tr) else np.nan
    return dict(M_mult=M, N_mult=N, protocol=proto, scenario=scen, seed=seed, t_on=ton, G=m["G"], G_frac=m["G_frac"],
                recovered=m["recovered"], recovery_time=m["recovery_time"], healthy_at_end=m["healthy_at_end"],
                drop_rate=m["drop_rate"], rejection_rate=m["rejection_rate"],
                C=capacity_C(r.log, sc.T, S0, att=att), p99_all=float(np.percentile(c, 99)) if len(c) else np.nan,
                share_congested=cong)


def stage_check(a):
    """Old controllers must give exactly the published numbers after the simulator change."""
    E = pd.read_csv(ROOT / "results/sweep_C2_E.csv")
    specs = {"laminf_thinf_FIFO": {"kind": "fixed"}, "lam0.7_th0.5_LIFO": {"kind": "fixed", "lam_mult": 0.7,
             "theta_mult": 0.5, "policy": "LIFO"}, "B2_AIMD": {"kind": "aimd"},
             "lam0.3_thinf_FIFO": {"kind": "fixed", "lam_mult": 0.3}}
    rows = []
    for cfg, spec in specs.items():
        for scen in ALL:
            for i in range(2):
                seed = test_seed(scen, i)
                ton = escape_t_on(scenario(scen), service(), mu0(), seed)[0]
                m = run_episode(scenario(scen), service(), mu0(), spec, seed, t_on=ton)
                ref = E[(E.config == cfg) & (E.scenario == scen) & (E.seed == seed)].G.iloc[0]
                rows.append(abs(m["G"] - ref))
    print(f"regression: {len(rows)} episodes, max |G - published G| = {max(rows):.3e}")


def stage_val(a):
    S0 = json.loads(CALIB_FILE.read_text())["S0_service_median_s"]
    jobs = [(s, val_seed(s, i), M, N, "E", S0) for M, N in GRID for s in TRAIN for i in range(10)]
    with Pool(a.procs) as pool:
        df = pd.DataFrame(pool.map(episode, jobs, chunksize=4))
    OUT.mkdir(exist_ok=True)
    df.to_csv(OUT / "muc57_val.csv", index=False)
    t = df.groupby(["M_mult", "N_mult"]).agg(G_mean=("G", "mean"), G_frac_mean=("G_frac", "mean"),
                                             escaped=("recovered", "sum"), n=("G", "size")).reset_index()
    per = df.groupby(["M_mult", "N_mult", "scenario"]).G_frac.mean().unstack()[TRAIN].reset_index()
    t = t.merge(per, on=["M_mult", "N_mult"]).sort_values("G_mean", ascending=False)
    t["chosen"] = False; t.iloc[0, t.columns.get_loc("chosen")] = True
    t.to_csv(OUT / "muc57_val_table.csv", index=False)
    print(t.round(3).to_string(index=False))


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for k, i in enumerate(o):
        run = max(run, min(1.0, (m - k) * p[i])); adj[i] = run
    return adj


def stage_test(a):
    S0 = json.loads(CALIB_FILE.read_text())["S0_service_median_s"]
    v = pd.read_csv(OUT / "muc57_val_table.csv")
    M, N = v[v.chosen].iloc[0][["M_mult", "N_mult"]]
    jobs = [(s, test_seed(s, i), M, N, p, S0) for p in ("E", "P") for s in ALL for i in range(20)]
    with Pool(a.procs) as pool:
        df = pd.DataFrame(pool.map(episode, jobs, chunksize=4))
    df.to_csv(OUT / "muc57_test.csv", index=False)
    # BestFixed on the same seeds (sweep C2, both protocols) and normalized score refs (decision 48.2)
    rows = []
    for proto, f in (("E", "sweep_C2_E.csv"), ("P", "sweep_C2_P.csv")):
        S = pd.read_csv(ROOT / "results" / f)
        b4 = S[S.config == "lam0.7_th0.5_LIFO"]
        b0 = S[S.config == "laminf_thinf_FIFO"].groupby("scenario").G_frac.mean()
        mg = S[S.config.str.startswith("lam")].groupby(["scenario", "config"]).G.mean()
        b5 = mg.groupby(level=0).idxmax().map(lambda x: x[1])
        or5 = {s: S[(S.config == b5[s]) & (S.scenario == s)].G_frac.mean() for s in ALL}
        d = df[df.protocol == proto]
        for s in ALL:
            x = d[d.scenario == s].set_index("seed").sort_index()
            y = b4[b4.scenario == s].set_index("seed").loc[x.index]
            score = lambda g: 100 * (g - b0[s]) / (or5[s] - b0[s]) if or5[s] - b0[s] > 1e-9 else np.nan
            diff = x.G - y.G
            rows.append(dict(protocol=proto, scenario=s, G_frac_codel=x.G_frac.mean(), G_frac_bestfixed=y.G_frac.mean(),
                             score_codel=score(x.G_frac.mean()), score_bestfixed=score(y.G_frac.mean()),
                             escaped_codel=int(x.recovered.sum()), escaped_bestfixed=int(y.recovered.sum()),
                             escape_time_med_codel=x.recovery_time[np.isfinite(x.recovery_time)].median(),
                             escape_time_med_bestfixed=y.recovery_time[np.isfinite(y.recovery_time)].median(),
                             C_med_codel=x.C.median(), p99_med_codel=x.p99_all.median(),
                             drop_rate_codel=x.drop_rate.mean(), drop_rate_bestfixed=y.drop_rate.mean(),
                             share_congested_codel=x.share_congested.mean(),
                             p_mw=mannwhitneyu(x.G, y.G, alternative="two-sided").pvalue,
                             p_wilcoxon=wilcoxon(x.G, y.G).pvalue if (diff != 0).any() else 1.0,
                             median_diff_G=float(diff.median())))
    t = pd.DataFrame(rows)
    for proto in ("E", "P"):
        k = (t.protocol == proto) & t.scenario.isin(TRAIN)
        t.loc[k, "p_mw_holm"] = holm(t.loc[k, "p_mw"])
        t.loc[k, "p_wilcoxon_holm"] = holm(t.loc[k, "p_wilcoxon"])
    t.to_csv(OUT / "muc57_vs_bestfixed.csv", index=False)
    pd.set_option("display.width", 250)
    print(f"chosen on validation: M = {M} d, N = {N} d")
    print(t.round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["check", "val", "test", "directional"], required=True)
    ap.add_argument("--procs", type=int, default=None)
    a = ap.parse_args()
    if a.stage == "directional":
        return directional()
    {"check": stage_check, "val": stage_val, "test": stage_test}[a.stage](a)



def directional():
    """One-sided tests in both directions (Holm over the 6 training scenarios), mean and median differences,
    Hodges-Lehmann shift and per-seed wins -> results/phaseC/muc57_directional.csv"""
    t = pd.read_csv(OUT / "muc57_test.csv")
    rows = []
    for proto, f in (("E", "sweep_C2_E.csv"), ("P", "sweep_C2_P.csv")):
        S = pd.read_csv(ROOT / "results" / f); b4 = S[S.config == "lam0.7_th0.5_LIFO"]
        m = t[t.protocol == proto].merge(b4[["scenario", "seed", "G", "G_frac"]], on=["scenario", "seed"],
                                         suffixes=("", "_bf"))
        for s in ALL:
            x = m[m.scenario == s]
            hl = float(np.median(np.subtract.outer(x.G.to_numpy(), x.G_bf.to_numpy())))
            rows.append(dict(protocol=proto, scenario=s, G_codel=x.G.mean(), G_bestfixed=x.G_bf.mean(),
                             mean_diff_G=(x.G - x.G_bf).mean(), median_paired_diff_G=(x.G - x.G_bf).median(),
                             hodges_lehmann_G=hl, rel_mean_diff=(x.G.mean() / x.G_bf.mean() - 1),
                             seeds_codel_higher=int((x.G > x.G_bf).sum()),
                             mw_p_greater=mannwhitneyu(x.G, x.G_bf, alternative="greater").pvalue,
                             mw_p_less=mannwhitneyu(x.G, x.G_bf, alternative="less").pvalue,
                             wx_p_greater=wilcoxon(x.G, x.G_bf, alternative="greater").pvalue,
                             wx_p_less=wilcoxon(x.G, x.G_bf, alternative="less").pvalue))
    d = pd.DataFrame(rows)
    for proto in ("E", "P"):
        k = (d.protocol == proto) & d.scenario.isin(TRAIN)
        for c in ("mw_p_greater", "mw_p_less", "wx_p_greater", "wx_p_less"):
            d.loc[k, c + "_holm"] = holm(d.loc[k, c])
    d.to_csv(OUT / "muc57_directional.csv", index=False)
    pd.set_option("display.width", 250)
    print(d.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
