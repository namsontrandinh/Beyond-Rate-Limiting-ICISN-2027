"""E5 (decision 53): AIMD on the JVM, Spike, protocol E (ctl_on = 90 s), and the regression check of 53.3.

For every run dir (events.csv, params.txt, lambda.csv for AIMD) under RUNS whose name starts with PREFIX:
  validity (decision 32), first meta = 1, G, G_frac, escaped / escape time, healthy at end,
  C_mid on [120, 150) and C_end on [270, 300) (S0_JVM = 100.4 ms), rejection rate,
  p99 of all completed attempts and of the useful ones (r <= d) on [ctl_on, T), mean lambda after ctl_on.
AIMD runs: the law check replays lambda.csv from events.csv (completions in [t-1, t), numpy p95, queue length)
and counts the seconds where the logged decision differs from the rule.
With --vs-e3: Mann-Whitney U (two-sided) of G, AIMD vs BestFixed of E3 (results/phaseE/e3_jvm_metrics.csv).

  python experiments/e5_metrics.py jvm_testbed/controlled/runs --prefix e5_ --out results/phaseE/e5_aimd_jvm_metrics.csv --vs-e3
  python experiments/e5_metrics.py jvm_testbed/controlled/runs --prefix e5chk_       # regression check (53.3)
"""
import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from common import ROOT
from metrics import attempt_table, episode_metrics, first_meta_time, load_log, pre_trigger_check, service_median

MU0, S0 = 262.0, 0.1004


def params(r):
    return dict(l.split("=", 1) for l in (r / "params.txt").read_text().splitlines() if "=" in l)


def law_check(log, lam, d, mu0, alpha=0.05, beta=0.7, thr=0.5, lo=0.1, hi=1.5):
    """Replay the AIMD rule on the logged seconds; returns (#decisions, #congested-flag mismatches, max |lambda err|)."""
    ev = log.pivot_table(index="attempt_id", columns="type", values="t", aggfunc="first")
    comp = ev.dropna(subset=["complete"])
    r, tc = (comp.complete - comp.arrive).to_numpy(), comp.complete.to_numpy()
    adm = ev["admit"].to_numpy() if "admit" in ev else np.full(len(ev), np.nan)
    st = ev["start"].to_numpy() if "start" in ev else np.full(len(ev), np.nan)
    dr = ev["drop"].to_numpy() if "drop" in ev else np.full(len(ev), np.nan)
    lam_v = lam["lambda"].to_numpy(); t_v = lam["t"].to_numpy()
    n_bad, err = 0, 0.0
    for i in range(1, len(lam)):
        t = t_v[i]
        x = r[(tc >= t - 1) & (tc < t)]
        if len(x):
            cong = np.percentile(x, 95) > thr * d
        else:
            q = np.sum((adm <= t) & ~(st <= t) & ~(dr <= t))
            cong = q > 0
        n_bad += int(cong != bool(lam.congested.iloc[i]))
        exp = lam_v[i - 1] * beta if lam.congested.iloc[i] else lam_v[i - 1] + alpha * mu0
        exp = min(max(exp, lo * mu0), hi * mu0)
        err = max(err, abs(exp - lam_v[i]))
    return len(lam) - 1, n_bad, err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs")
    ap.add_argument("--prefix", default="e5_")
    ap.add_argument("--out", default=None)
    ap.add_argument("--vs-e3", action="store_true")
    a = ap.parse_args()
    rows = []
    for r in sorted(Path(a.runs).glob(f"{a.prefix}*")):
        if not (r / "events.csv").exists():
            continue
        p = params(r); T = float(p["T"]); d = float(p["d"]); on = float(p["ctl_on"])
        log = load_log(r / "events.csv")
        att = attempt_table(log)
        m = episode_metrics(log, T, MU0, d, on, t_from=on, att=att)
        m.update(pre_trigger_check(log, T, MU0, d, float(p.get("trig_start", 60)), warmup=20))
        c = att[(att.t_complete >= on) & (att.t_complete < T)].r.to_numpy()
        row = {"run": r.name, "cfg": r.name[len(a.prefix):].rsplit("_s", 1)[0], "seed": int(p["seed"]), **m,
               "first_meta": first_meta_time(log, T, MU0, d),
               "C_mid": service_median(log, 120, 150) / S0, "C_end": service_median(log, 270, 300) / S0,
               "p99_all": float(np.percentile(c, 99)) if len(c) else math.nan,
               "p99_useful": float(np.percentile(c[c <= d], 99)) if (c <= d).any() else math.nan}
        if (r / "lambda.csv").exists():
            lam = pd.read_csv(r / "lambda.csv")
            row["lambda_mean_mult"] = float(lam[lam.t < T].lambda_mult.mean())
            row["lambda_min_mult"] = float(lam[lam.t < T].lambda_mult.min())
            n, bad, err = law_check(log, lam, d, MU0)
            row.update(law_decisions=n, law_flag_mismatch=bad, law_lambda_max_err=err)
        rows.append(row)
    df = pd.DataFrame(rows)
    cols = [c for c in ["run", "valid", "pre_gp_frac", "first_meta", "G", "G_frac", "recovered", "recovery_time",
                        "healthy_at_end", "C_mid", "C_end", "rejection_rate", "p99_all", "p99_useful",
                        "lambda_mean_mult", "lambda_min_mult", "law_decisions", "law_flag_mismatch",
                        "law_lambda_max_err"] if c in df]
    pd.set_option("display.width", 250)
    print(df[cols].round(3).to_string(index=False))
    if a.out:
        df.to_csv(a.out, index=False)
    if a.vs_e3:
        e3 = pd.read_csv(ROOT / "results/phaseE/e3_jvm_metrics.csv")
        b4 = e3[e3.cfg == "B4"].G
        g = df[df.cfg == "aimd"].G
        print(f"AIMD G mean {g.mean():.1f} vs E3 BestFixed {b4.mean():.1f}:", mannwhitneyu(g, b4, alternative="two-sided"))


if __name__ == "__main__":
    main()
