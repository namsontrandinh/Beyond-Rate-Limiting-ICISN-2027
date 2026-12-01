"""Figure 1: S1 under B0 (no control) - the system stays degraded after the trigger.

  python experiments/plot_fig1.py [--seed 1] [--out figures/fig1_stuck_s1.pdf]
Panels share the time axis (no dual y-axes): (a) rates, (b) queue length, (c) memory pressure.
"""
from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from common import ROOT, mu0, run_episode, scenario, service  # noqa: E402
from metrics import attempt_table, bin_series  # noqa: E402

C1, C2, C3 = "#257de0", "#f47230", "#00b894"     # categorical slots 1-3 (fixed order)
INK, INK2, GRID = "#222222", "#6b6b6b", "#e6e6e6"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="S1")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default=str(ROOT / "figures" / "fig1_stuck_s1.pdf"))
    a = ap.parse_args()
    sc, mu = scenario(a.scenario), mu0()
    m, r = run_episode(sc, service(), mu, {"kind": "fixed"}, a.seed, keep=True)
    s = bin_series(attempt_table(r.log), sc.T, sc.client.timeout)
    tr = r.trace
    t = s["t"] + 0.5

    plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                         "xtick.color": INK2, "ytick.color": INK2})
    fig, ax = plt.subplots(3, 1, figsize=(3.5, 4.2), sharex=True,
                           gridspec_kw={"height_ratios": [1.6, 1, 1]})
    series = [("arr_orig", "original arrivals", C1), ("arr_total", "total load (incl. retries)", C2),
              ("goodput", "goodput", C3)]
    for col, lab, c in series:
        y = s[col] / mu
        ax[0].plot(t, y, color=c, lw=1.2, label=lab)
    ax[0].set_ylabel("rate / $\\mu_0$")
    ax[0].legend(loc="upper right", frameon=False, fontsize=6.5)
    ax[1].plot(tr["t"], tr["queue_len"], color=C1, lw=1.2)
    ax[1].set_yscale("symlog", linthresh=10)
    ax[1].set_ylabel("queue length")
    ax[2].plot(tr["t"], tr["U_f"], color=C1, lw=1.2)
    ax[2].set_ylabel("memory\npressure $U_f$")
    ax[2].set_xlabel("time (s)")
    for x in ax:
        x.axvspan(*sc.trigger, color="#cfcfcf", alpha=0.6, lw=0)
        x.grid(axis="y", color=GRID, lw=0.6)
        x.spines[["top", "right"]].set_visible(False)
    ax[0].text(sc.trigger[1] + 2, ax[0].get_ylim()[1] * 0.92, "trigger", color=INK2, fontsize=6.5)
    ax[0].set_xlim(0, sc.T)
    fig.tight_layout(h_pad=0.4)
    fig.savefig(a.out)
    fig.savefig(a.out.replace(".pdf", ".png"), dpi=200)
    print(a.out, {k: m[k] for k in ("G_frac", "M", "recovered")})


if __name__ == "__main__":
    main()
