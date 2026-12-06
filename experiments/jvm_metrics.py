"""Metrics for controlled-JVM runs, with the SAME module as the simulator.

  python experiments/jvm_metrics.py --mu0 <MU0_JVM> RUN_DIR [RUN_DIR ...] [--out results/jvm_runs.csv] [--warmup 20]
Runs with ctl_on are scored on [ctl_on, T) (protocol E). Each run gets the decision-32
pre-trigger check (valid = goodput >= 0.9 x load on [warmup, trig_start) and no meta = 1 there).
Each RUN_DIR has events.csv and params.txt (key=value, as written by run_ctl.sh).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from common import ROOT  # noqa: F401  (sets sys.path)
from metrics import episode_metrics, load_log, pre_trigger_check


def params(run: Path) -> dict:
    p = {}
    for line in (run / "params.txt").read_text().splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            p[k.strip()] = v.strip()
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--mu0", type=float, required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--warmup", type=float, default=20.0, help="start of the pre-trigger check window (s)")
    a = ap.parse_args()
    rows = []
    for r in map(Path, a.runs):
        p = params(r)
        T = float(p.get("T", 300)); d = float(p.get("d", 1.0))
        ts = float(p.get("trig_start", 60))
        te = ts + float(p.get("trig_dur", 10))
        on = p.get("ctl_on")
        t_from = float(on) if on not in (None, "", "0") else None   # protocol E window [ctl_on, T)
        log = load_log(r / "events.csv")
        m = episode_metrics(log, T, a.mu0, d, t_from if t_from is not None else te, t_from=t_from if t_from is not None else 0.0)
        m.update(pre_trigger_check(log, T, a.mu0, d, ts, warmup=a.warmup))   # decision 32
        rows.append({"run": r.name, **{k: p.get(k) for k in ("lambda", "theta", "policy", "seed",
                                                              "trig_mult", "stall")}, **m})
        print(r.name, {k: round(v, 3) if isinstance(v, float) else v for k, v in m.items()})
    bad = [x["run"] for x in rows if not x["valid"]]
    print(f"decision 32: {len(rows) - len(bad)}/{len(rows)} valid; excluded (collapsed before trigger): {bad}")
    if a.out:
        pd.DataFrame(rows).to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
