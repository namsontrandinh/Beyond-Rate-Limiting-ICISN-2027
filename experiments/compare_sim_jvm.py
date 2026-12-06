"""Simulator vs. ORIGINAL JVM testbed (phase A runs) on the same conditions -> fig_sim_vs_testbed.

For each phase A run directory (after jvm_testbed/phaseA/summarize.py: series.csv, params.txt,
summary_phaseA.csv in its parent) we rebuild Huang's timeline in the simulator:
  warm-up 100 RPS for 20 s, 10 s pause, Poisson at `rps`, client stall of `trigger_ms` starting
  30 s later (backlog sent at the end of the stall), no client timeout/retry (Huang has none),
  heap from the run. Then we overlay completions/s, backlog and mean latency, aligned on trigger start.

  python experiments/compare_sim_jvm.py RUN_DIR [RUN_DIR ...] [--service scenarios/service.yaml]
         [--seeds 5] [--out figures/fig_sim_vs_testbed.pdf]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import ROOT, Fixed, Simulator  # noqa: E402
from sim.config import ClientConfig, Scenario, load_service  # noqa: E402

C_JVM, C_SIM = "#257de0", "#f47230"


def read_params(run: Path) -> dict:
    return dict(l.split("=", 1) for l in (run / "params.txt").read_text().splitlines() if "=" in l)


def sim_series(rps, trig_s, heap_mb, T_after, svc, seed):
    t_trig = 60.0                      # 20 s warm-up + 10 s pause + 30 s of load (Huang's offsets)
    T = t_trig + trig_s + T_after
    sc = Scenario(name="huang", T=T, trigger=[t_trig, t_trig + trig_s],
                  stall=[t_trig, t_trig + trig_s] if trig_s > 0 else None,
                  segments=[[0, 20, 100.0], [20, 30, 0.0], [30, T, float(rps)]],
                  client=ClientConfig(timeout=30.0, max_retries=0, backoff=[0.0]),  # no retries; tail = 30 s
                  service_overrides={"heap_mb": heap_mb})
    r = Simulator(sc, svc, 1.0, Fixed(), seed, record_log=False).run()
    tr = r.trace
    return pd.DataFrame({"x": tr["t"] - 0.5 - t_trig, "completions": tr["completions_rate"],
                         "backlog": tr["queue_len"] + tr["running"], "latency": tr["lat_mean"]})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--service", default=str(ROOT / "scenarios" / "service.yaml"))
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--after", type=float, default=150.0, help="seconds simulated after the trigger")
    ap.add_argument("--out", default=str(ROOT / "figures" / "fig_sim_vs_testbed.pdf"))
    a = ap.parse_args()
    svc = load_service(a.service)
    runs = [Path(r) for r in a.runs]
    fig, axes = plt.subplots(3, len(runs), figsize=(3.0 * len(runs), 5.2), sharex="col", squeeze=False)
    for j, run in enumerate(runs):
        p = read_params(run)
        rps, trig_s = int(p["rps"]), int(p["trigger_ms"]) / 1000
        heap_mb = float(p["heap"].rstrip("mM"))
        js = pd.read_csv(run / "series.csv")
        summ = pd.read_csv(run.parent / "summary_phaseA.csv").set_index("run").loc[run.name]
        jx = js["sec"] + 0.5 - float(summ["trigger_start_s"])
        jvm = pd.DataFrame({"x": jx, "completions": js["completions"], "backlog": js["in_system"],
                            "latency": js["latency_mean"]})
        sims = [sim_series(rps, trig_s, heap_mb, a.after, svc, s) for s in range(a.seeds)]
        for i, (col, lab) in enumerate([("completions", "completions / s"), ("backlog", "in system"),
                                        ("latency", "mean latency (s)")]):
            ax = axes[i, j]
            for k, s in enumerate(sims):
                ax.plot(s["x"], s[col], color=C_SIM, lw=0.9, alpha=0.8, label="simulator" if k == 0 else None)
            ax.plot(jvm["x"], jvm[col], color=C_JVM, lw=1.0, label="JVM testbed")
            ax.axvspan(0, trig_s, color="#cfcfcf", alpha=0.6, lw=0)
            if col != "completions":
                ax.set_yscale("log")
            if j == 0:
                ax.set_ylabel(lab, fontsize=7)
            ax.tick_params(labelsize=6)
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_xlim(-30, a.after)
        axes[0, j].set_title(f"{rps} RPS, stall {trig_s:g} s, heap {p['heap']}", fontsize=7)
        axes[-1, j].set_xlabel("time since trigger start (s)", fontsize=7)
    axes[0, 0].legend(fontsize=6, frameon=False)
    fig.tight_layout()
    fig.savefig(a.out)
    fig.savefig(a.out.replace(".pdf", ".png"), dpi=180)
    print(a.out)


if __name__ == "__main__":
    main()
