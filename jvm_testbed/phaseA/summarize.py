#!/usr/bin/env python3
"""Phase A: summarize runs of Huang et al.'s ORIGINAL GC testbed.

For every run directory (containing job.csv, gc.csv, params.txt) this script:
  * puts all timestamps on one clock (seconds of JVM uptime, same clock as jstat),
  * writes per-second series  -> <run>/series.csv
  * writes the event log in our schema (attempt_index is always 0: no retries
    in the original testbed)  -> <run>/events.csv.gz
  * draws one figure          -> <run>/timeline.png
  * computes run-level labels -> <runs_dir>/summary_phaseA.csv

Labels computed:
  huang_success   Huang's criterion, recomputed offline (the original code exits early
                  on success and then never writes job.csv, so we run with detection off).
  meta_*          our meta(t) definition (kappa=0.5, eta=1.0, delta=5 s, T_m=10 s) with a post-hoc d,
                  because the original testbed has no client timeout.
  end_*           simple "state at the end of the load" numbers, for eyeballing.

Usage: python3 summarize.py RUNS_DIR [--d 1.0] [--mu0 RPS | --mu0 256m=268 384m=318] [--kappa 0.5] [--eta 0.9] [--tm 10] [--delta 5]
"""
import argparse
import gzip
import math
from pathlib import Path

import numpy as np
import pandas as pd

WARMUP_REQS = 2000          # Global.num_warmup_reqs = (1/0.01) * 20
TRIGGER_OFFSET_S = 30       # Global.trigger_offset = 20 + 10000/1000
HUANG_STABILIZE_S = 10
HUANG_WINDOW_S = 30


def read_params(run: Path) -> dict:
    p = {}
    for line in (run / "params.txt").read_text().splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            p[k.strip()] = v.strip()
    p["rps"] = int(p["rps"])
    p["trigger_ms"] = int(p["trigger_ms"])
    return p


def load_jobs(run: Path) -> pd.DataFrame:
    df = pd.read_csv(run / "job.csv")
    # arrival_t/start_t/completion_t: System.nanoTime(); arrival_t is the SCHEDULED Poisson
    # arrival (Huang's latency = completion_t - arrival_t, so it includes generator stalls).
    # *_uptime: JVM uptime in ms at push/completion. Push time >= scheduled time, so the
    # nanoTime offset of the uptime clock is max(arrival_t - arrival_uptime*1e6).
    pushed = df["arrival_uptime"] > 0
    base = (df.loc[pushed, "arrival_t"] - df.loc[pushed, "arrival_uptime"] * 1e6).max()
    out = pd.DataFrame({"i": np.arange(len(df))})
    out["t_arrive"] = np.where(pushed, (df["arrival_t"] - base) / 1e9, np.nan)
    out["t_push"] = np.where(pushed, df["arrival_uptime"] / 1e3, np.nan)
    out["t_start"] = np.where(df["start_t"] > 0, (df["start_t"] - base) / 1e9, np.nan)
    out["t_complete"] = np.where(df["completion_t"] > 0, (df["completion_t"] - base) / 1e9, np.nan)
    out["r"] = out["t_complete"] - out["t_arrive"]
    return out


def load_gc(run: Path) -> pd.DataFrame | None:
    f = run / "gc.csv"
    if not f.exists() or f.stat().st_size == 0:
        return None
    g = pd.read_csv(f, sep=r"\s+")
    g = g[["Timestamp", "GCT", "FGC", "O"]].apply(pd.to_numeric, errors="coerce").dropna()
    g["sec"] = np.floor(g["Timestamp"]).astype(int)
    agg = g.groupby("sec").agg(GCT=("GCT", "last"), FGC=("FGC", "last"), O=("O", "mean"))
    agg["gc_frac"] = agg["GCT"].diff().clip(lower=0)          # seconds of GC per second
    agg["full_gc"] = agg["FGC"].diff().clip(lower=0)
    return agg[["gc_frac", "full_gc", "O"]]


def per_second(j: pd.DataFrame, d: float, t_end: int) -> pd.DataFrame:
    bins = np.arange(0, t_end + 1)
    arr = np.histogram(j["t_arrive"].dropna(), bins)[0]
    done = j.dropna(subset=["t_complete"])
    comp = np.histogram(done["t_complete"], bins)[0]
    good = np.histogram(done.loc[done["r"] <= d, "t_complete"], bins)[0]
    lat_sum = np.histogram(done["t_complete"], bins, weights=done["r"])[0]
    s = pd.DataFrame({"sec": bins[:-1], "arrivals": arr, "completions": comp, "goodput": good})
    s["latency_mean"] = np.where(comp > 0, lat_sum / np.maximum(comp, 1), np.nan)
    # number in system (queued + running) at the end of each second
    a_cum = np.searchsorted(np.sort(j["t_push"].dropna()), bins[1:], side="right")
    c_cum = np.searchsorted(np.sort(done["t_complete"]), bins[1:], side="right")
    s_cum = np.searchsorted(np.sort(j["t_start"].dropna()), bins[1:], side="right")
    s["in_system"] = a_cum - c_cum
    s["running"] = s_cum - c_cum
    s["queued"] = np.maximum(a_cum - s_cum, 0)   # ms-vs-ns clock rounding can give -1
    return s


def _parse_mu0(v: str) -> dict:
    if "=" in v:
        k, x = v.split("=", 1)
        return {k: float(x)}
    return {"*": float(v)}


def meta_series(s: pd.DataFrame, mu0: float, kappa: float, eta: float, tm: int,
                delta: int = 5) -> np.ndarray:
    """meta(t) of the paper, evaluated on a delta-second grid and held for each second.

    Rates are averaged over aligned delta-second sub-intervals; meta = 1 at grid point t
    iff every sub-interval in [t - tm, t) has  lam <= eta*mu0  and  gp < kappa*lam.
    Same logic as metrics/core.py:meta_series (delta = 5 s, T_m = 10 s decided 01/12).
    """
    if tm % delta:
        raise ValueError("tm must be a multiple of delta")
    n = len(s) // delta
    lam = s["arrivals"].to_numpy(float)[:n * delta].reshape(n, delta).mean(1)
    gp = s["goodput"].to_numpy(float)[:n * delta].reshape(n, delta).mean(1)
    bad = (lam <= eta * mu0) & (gp < kappa * lam)
    w = tm // delta
    grid_meta = np.zeros(n, dtype=int)
    c = np.concatenate([[0], np.cumsum(bad)])
    if n > w:
        j = np.arange(w, n)
        grid_meta[w:] = (c[j] - c[j - w] == w)
    meta = np.zeros(len(s), dtype=int)
    meta[:n * delta] = np.repeat(grid_meta, delta)      # hold until the next grid point
    return meta


def huang_criterion(j: pd.DataFrame, rps: int, trig_ms: int):
    lo, hi = WARMUP_REQS, WARMUP_REQS + rps * TRIGGER_OFFSET_S
    base = j.loc[(j["i"] > lo) & (j["i"] < hi), "r"].mean()
    start_idx = WARMUP_REQS + rps * (TRIGGER_OFFSET_S + trig_ms / 1e3 + HUANG_STABILIZE_S)
    after = j[(j["i"] > start_idx) & j["t_complete"].notna()].sort_values("t_complete")
    good = (after["r"] < 1.1 * base).cumsum()            # cumulative, as in the Java code
    hit = after.loc[good > HUANG_WINDOW_S * rps, "t_complete"]
    return base, (not hit.empty), (hit.iloc[0] if not hit.empty else math.inf)


def write_events(j: pd.DataFrame, run: Path):
    parts = []
    # 'arrive' = when the task reaches the server (push time), consistent with the simulator,
    # where a stalled client sends its backlog late. Huang's latency (scheduled time) is kept
    # separately in series.csv / huang_* columns.
    for typ, col in [("arrive", "t_push"), ("admit", "t_push"), ("start", "t_start"),
                     ("complete", "t_complete")]:
        x = j[["i", col]].dropna().rename(columns={"i": "attempt_id", col: "t"})
        x["type"] = typ
        parts.append(x)
    ev = pd.concat(parts)
    ev["request_id"] = ev["attempt_id"]
    ev["attempt_index"] = 0
    ev = ev.sort_values(["t", "attempt_id"], kind="stable")
    with gzip.open(run / "events.csv.gz", "wt") as fh:
        ev[["attempt_id", "request_id", "attempt_index", "t", "type"]].to_csv(fh, index=False)


def plot(run: Path, s: pd.DataFrame, p: dict, trig: tuple | None, title: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(4, 1, figsize=(9, 9), sharex=True)
    ax[0].plot(s["sec"], s["arrivals"], label="arrivals/s")
    ax[0].plot(s["sec"], s["completions"], label="completions/s")
    ax[0].plot(s["sec"], s["goodput"], label="goodput/s (r<=d)")
    ax[0].legend(fontsize=8)
    ax[1].plot(s["sec"], s["queued"], label="queued")
    ax[1].plot(s["sec"], s["running"], label="running")
    ax[1].set_yscale("symlog"); ax[1].legend(fontsize=8)
    ax[2].plot(s["sec"], s["latency_mean"]); ax[2].set_yscale("log"); ax[2].set_ylabel("latency (s)")
    if "gc_frac" in s:
        ax[3].plot(s["sec"], s["gc_frac"], label="GC s per s")
        ax3b = ax[3].twinx(); ax3b.plot(s["sec"], s["O"], color="grey", alpha=.5); ax3b.set_ylabel("Old %")
    if "meta" in s:
        ax[3].fill_between(s["sec"], 0, s["meta"], step="post", alpha=.2, color="red", label="meta(t)")
    ax[3].legend(fontsize=8); ax[3].set_xlabel("JVM uptime (s)")
    if trig:
        for a in ax:
            a.axvspan(trig[0], trig[1], color="orange", alpha=.2)
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(run / "timeline.png", dpi=110)
    plt.close(fig)


def summarize_run(run: Path, a) -> dict:
    p = read_params(run)
    j = load_jobs(run)
    rps, trig_ms = p["rps"], p["trigger_ms"]
    t_end = int(np.nanmax(j[["t_arrive", "t_complete"]].to_numpy())) + 2
    s = per_second(j, a.d, t_end)
    gc = load_gc(run)
    if gc is not None:
        s = s.merge(gc, left_on="sec", right_index=True, how="left")

    gen_end = float(j["t_arrive"].max())                 # last scheduled arrival
    trig = None
    row = {"run": run.name, **{k: p[k] for k in ("rps", "trigger_ms", "exp_s", "heap")},
           "n_req": len(j), "n_unfinished": int(j["t_complete"].isna().sum()),
           "gen_end_s": round(gen_end, 1)}
    if trig_ms >= 0 and len(j) > WARMUP_REQS + rps * TRIGGER_OFFSET_S:
        t0 = float(j.loc[WARMUP_REQS + rps * TRIGGER_OFFSET_S, "t_arrive"])
        trig = (t0, t0 + trig_ms / 1e3)
        base, ok, t_hit = huang_criterion(j, rps, trig_ms)
        row.update(trigger_start_s=round(t0, 1), base_latency_ms=round(base * 1e3, 2),
                   huang_success=ok, huang_success_time_after_trigger_s=round(t_hit - trig[1], 1))
    # Without --mu0, condition (i) of meta(t) cannot be evaluated. Earlier versions used
    # mu0 = rps/eta, but Poisson noise pushes single seconds above rps, so (i) failed at random
    # and meta came out ~0 even during a long zero-goodput stretch (bug found on the 01/12 smoke run).
    # Now: no mu0 -> mu0 = inf -> (i) always true -> meta reflects condition (ii) only; flagged in meta_mu0.
    mu0 = a.mu0.get(row["heap"], a.mu0.get("*")) if a.mu0 else None
    row["meta_mu0"] = mu0 if mu0 else "none(ii-only)"
    mu0 = mu0 or math.inf
    s["meta"] = meta_series(s, mu0, a.kappa, a.eta, a.tm, a.delta)
    if trig:
        win = s[(s["sec"] >= trig[1]) & (s["sec"] < gen_end)]
        row["meta_frac_after_trigger"] = round(win["meta"].mean(), 3) if len(win) else np.nan
        last0 = win.loc[win["meta"] == 1, "sec"]
        row["meta_recovery_s"] = (0.0 if last0.empty else
                                  (math.inf if last0.max() >= win["sec"].max() else
                                   float(last0.max() + 1 - trig[1])))
    tail = s[(s["sec"] >= gen_end - 30) & (s["sec"] < gen_end)]
    row.update(end_arrivals_ps=round(tail["arrivals"].mean(), 1),
               end_goodput_ps=round(tail["goodput"].mean(), 1),
               end_completions_ps=round(tail["completions"].mean(), 1),
               end_queued=int(tail["queued"].iloc[-1]) if len(tail) else np.nan,
               end_latency_s=round(tail["latency_mean"].mean(), 3),
               # >0: backlog still growing at the end; <0: draining (maybe just slow recovery)
               end_queue_slope_ps=(round(float(np.polyfit(tail["sec"], tail["queued"], 1)[0]), 2)
                                   if len(tail) > 2 else np.nan))
    if "gc_frac" in s:
        row["end_gc_frac"] = round(tail["gc_frac"].mean(), 3)
        pre = s[(s["sec"] >= (trig[0] - 20 if trig else 35)) & (s["sec"] < (trig[0] if trig else 60))]
        row["pre_gc_frac"] = round(pre["gc_frac"].mean(), 3)
    # GC algorithm: read it from gc.log (young-generation name), which is what actually ran.
    # JDK 8 prints no Use*GC flag when it falls back to Serial, so jvm_flags.txt alone is not enough.
    row["gc_algo"] = "?"
    gclog = run / "gc.log"
    if gclog.exists():
        head = gclog.read_text(errors="ignore")[:200_000]
        row["gc_algo"] = ("Serial" if "DefNew" in head else "Parallel" if "PSYoungGen" in head
                          else "G1" if "G1" in head else "?")
    s.to_csv(run / "series.csv", index=False)
    write_events(j, run)
    title = (f"{run.name}  rps={rps} trig={trig_ms}ms heap={p['heap']}  "
             f"huang_success={row.get('huang_success')}  meta_recovery={row.get('meta_recovery_s')}")
    plot(run, s, p, trig, title)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs_dir")
    ap.add_argument("--d", type=float, default=1.0, help="post-hoc client timeout (s)")
    ap.add_argument("--mu0", nargs="+", default=None, type=_parse_mu0,
                    help="one value for all runs (--mu0 268) or per heap (--mu0 256m=268 384m=318)")
    ap.add_argument("--kappa", type=float, default=0.5)
    ap.add_argument("--eta", type=float, default=1.0)   # decided 02/12 (item 10)
    ap.add_argument("--tm", type=int, default=10)
    ap.add_argument("--delta", type=int, default=5, help="meta(t) sub-interval length (s), decided 01/12")
    a = ap.parse_args()
    if a.mu0:   # list of {heap: mu0} dicts -> one dict
        a.mu0 = {k: v for d in a.mu0 for k, v in d.items()}
    rows = []
    for run in sorted(Path(a.runs_dir).iterdir()):
        if (run / "job.csv").exists() and (run / "params.txt").exists():
            try:
                rows.append(summarize_run(run, a))
                print("ok  ", run.name)
            except Exception as e:  # keep going, but report
                print("FAIL", run.name, repr(e))
    out = pd.DataFrame(rows)
    out.to_csv(Path(a.runs_dir) / "summary_phaseA.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(out.drop(columns=["run"], errors="ignore"))


if __name__ == "__main__":
    main()
