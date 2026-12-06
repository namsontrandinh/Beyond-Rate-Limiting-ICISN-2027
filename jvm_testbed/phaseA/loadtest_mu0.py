#!/usr/bin/env python3
"""Phase A step 1: estimate mu_0 (service capacity) from the load-test runs (runs/load_r*_h*).

Load test = Huang's original program with NO trigger, one fixed Poisson rate per run.
For each run we look only at the steady window: requests after Huang's warm-up
(index >= WARMUP_REQS), skipping the first SKIP_S seconds of real load.

Per run (columns of loadtest_mu0.csv):
  offered_ps      arrivals per second in the window (what the generator pushed)
  thru_ps         completions per second in the window (what the server delivered)
  backlog_slope   growth of (arrived - completed) per second over the window, from a linear fit.
                  ~0 -> server keeps up; > 0 -> queue grows without bound (overloaded)
  p50_s, p99_s    latency of requests that ARRIVED in the window (unfinished = +inf)
  gc_frac         seconds of GC per second (from jstat), mean over the window
  stable          thru >= 0.97*offered AND backlog_slope <= 0.02*offered

mu_0 rule (written down so it can go into the paper's testbed description):
  mu0_stable    = highest offered rate that is still stable   (lower bound of capacity)
  first_unstable= lowest offered rate that is NOT stable      (capacity is below this)
  mu0_overload  = median throughput of the unstable runs      (what the server really
                  delivers when overloaded; if < mu0_stable, GC is eating capacity)
  The step of the load test (50 RPS) is coarse: the script prints a finer RPS list
  for an optional refine pass between mu0_stable and first_unstable.

Usage: python3 loadtest_mu0.py runs [--skip 10]
Outputs: runs/loadtest_mu0.csv, runs/loadtest_mu0.png, a short report on stdout.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from summarize import WARMUP_REQS, load_gc, load_jobs, read_params  # noqa: E402


def _q(r: np.ndarray, q: float) -> float:
    """Quantile that tolerates +inf (unfinished requests): no interpolation between values,
    so the result is inf when the quantile falls among unfinished requests (instead of NaN)."""
    v = float(np.quantile(r, q, method="higher"))
    return v if np.isinf(v) else round(v, 3)


def analyse_run(run: Path, skip: float) -> dict:
    p = read_params(run)
    j = load_jobs(run).iloc[WARMUP_REQS:]
    j = j[j["t_arrive"].notna()]
    t0 = float(j["t_arrive"].min()) + skip
    t1 = float(j["t_arrive"].max())
    L = t1 - t0
    arr = j["t_arrive"].to_numpy()
    comp = j["t_complete"].to_numpy()
    offered = ((arr >= t0) & (arr < t1)).sum() / L
    thru = ((comp >= t0) & (comp < t1)).sum() / L
    # backlog(t) = arrived - completed, sampled once per second
    grid = np.arange(np.ceil(t0), np.floor(t1))
    a_cum = np.searchsorted(np.sort(arr), grid, side="right")
    c_cum = np.searchsorted(np.sort(comp[~np.isnan(comp)]), grid, side="right")
    backlog = a_cum - c_cum
    slope = float(np.polyfit(grid, backlog, 1)[0]) if len(grid) > 2 else np.nan
    win = j[(j["t_arrive"] >= t0) & (j["t_arrive"] < t1)]
    r = win["r"].fillna(np.inf).to_numpy()
    row = dict(run=run.name, heap=p["heap"], rps=p["rps"], window_s=round(L, 1),
               offered_ps=round(offered, 1), thru_ps=round(thru, 1),
               backlog_slope=round(slope, 2), backlog_end=int(backlog[-1]) if len(backlog) else -1,
               p50_s=_q(r, .5), p99_s=_q(r, .99),
               unfinished=int(win["t_complete"].isna().sum()))
    gc = load_gc(run)
    if gc is not None:
        g = gc[(gc.index >= t0) & (gc.index < t1)]
        row["gc_frac"] = round(float(g["gc_frac"].mean()), 3)
    row["stable"] = bool(thru >= 0.97 * offered and slope <= 0.02 * offered)
    return row


def estimate(df: pd.DataFrame) -> dict:
    st, un = df[df["stable"]], df[~df["stable"]]
    out = {"mu0_stable": float(st["offered_ps"].max()) if len(st) else np.nan,
           "rps_stable": int(st["rps"].max()) if len(st) else None,
           "first_unstable_rps": int(un["rps"].min()) if len(un) else None,
           "mu0_overload": float(un["thru_ps"].median()) if len(un) else np.nan}
    # sanity: stability should be monotone in rps
    bad = st[st["rps"] > (out["first_unstable_rps"] or 10**9)]
    out["non_monotone"] = list(bad["rps"])
    lo, hi = out["rps_stable"], out["first_unstable_rps"]
    out["refine_rps"] = list(range(lo + 10, hi, 10)) if lo and hi and hi - lo > 10 else []
    return out


def plot(df: pd.DataFrame, est: dict, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"256m": "#2a6fdb", "384m": "#d9822b"}
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    for heap, g in df.groupby("heap"):
        g = g.sort_values("rps"); c = colors.get(heap, "#555")
        ax[0].plot(g["offered_ps"], g["thru_ps"], "o-", color=c, lw=2, ms=6, label=f"heap {heap}")
        ax[1].plot(g["offered_ps"], g["p99_s"].replace(np.inf, np.nan), "o-", color=c, lw=2, ms=6, label=f"heap {heap}")
        if "gc_frac" in g and g["gc_frac"].notna().any():
            ax[2].plot(g["offered_ps"], g["gc_frac"], "o-", color=c, lw=2, ms=6, label=f"heap {heap}")
        un = g[~g["stable"]]
        ax[0].plot(un["offered_ps"], un["thru_ps"], "x", color="k", ms=9, mew=2)
    lim = df["offered_ps"].max() * 1.05
    ax[0].plot([0, lim], [0, lim], color="#999", lw=1, ls="--", label="thru = offered")
    ax[0].set(xlabel="offered (req/s)", ylabel="throughput (req/s)",
              title="throughput vs offered  (x = unstable)")
    ax[1].set(xlabel="offered (req/s)", ylabel="p99 latency (s)", yscale="log", title="p99 latency")
    ax[2].set(xlabel="offered (req/s)", ylabel="GC seconds per second", title="GC share")
    for a in ax:
        a.grid(alpha=.3)
        if a.get_legend_handles_labels()[0]:
            a.legend(frameon=False, fontsize=8)
    fig.suptitle(f"load test per heap — see stdout for mu0 per heap", fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", type=Path)
    ap.add_argument("--skip", type=float, default=10.0, help="seconds of real load skipped at the start")
    a = ap.parse_args()
    runs = sorted(d for d in a.runs.glob("load_r*_h*") if (d / "job.csv").exists())
    if not runs:
        sys.exit("no finished load_r*_h* runs found")
    df = pd.DataFrame([analyse_run(r, a.skip) for r in runs]).sort_values(["heap", "rps"])
    df.to_csv(a.runs / "loadtest_mu0.csv", index=False)
    pd.set_option("display.width", 200)
    print(df.drop(columns=["run"]).to_string(index=False))
    ests = {}
    for heap, g in df.groupby("heap"):
        e = estimate(g); ests[heap] = e
        print(f"\nheap {heap}: mu0_stable={e['mu0_stable']:.1f}/s (rps {e['rps_stable']}), "
              f"first unstable rps={e['first_unstable_rps']}, mu0_overload={e['mu0_overload']:.1f}/s")
        if e["non_monotone"]:
            print(f"  WARNING: stable again above the first unstable point at rps {e['non_monotone']} -> noise; repeat those")
        if e["refine_rps"]:
            print(f"  optional refine pass: HEAPS={heap} ./sweep.sh loadtest \"{' '.join(map(str, e['refine_rps']))}\"")
    plot(df, ests, a.runs / "loadtest_mu0.png")
    print(f"\nwrote {a.runs/'loadtest_mu0.csv'} and {a.runs/'loadtest_mu0.png'}")


if __name__ == "__main__":
    main()
