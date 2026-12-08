"""Figure 1 of the paper: one NoControl (B0) run stuck on the JVM testbed (E3, seed 1, scenario Spike = S1).

  python experiments/fig1_jvm.py RUN_DIR [OUT.pdf]
  e.g. python experiments/fig1_jvm.py jvm_testbed/controlled/runs/e3_B0_s1 results/fig1_stuck_jvm.pdf

Size: LNCS text width 12.2 cm x 3.5 cm, text 8-9 pt, vector PDF.
Left: original load, total load (with retries) and goodput, smoothed with a centred 5-s moving average
(the label grid step delta; retries arrive in 1-s waves). Right: queue length (admitted, not yet started or
dropped), every second. The trigger (60-70 s) is marked by a short bar and the label "trigger" above the
curves of the left panel (no shaded band: it read as a data column).
"""
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from metrics import attempt_table, bin_series, load_log  # noqa: E402

run = Path(sys.argv[1])
out = sys.argv[2] if len(sys.argv) > 2 else "results/fig1_stuck_jvm.pdf"
T = 300
ev = pd.read_csv(run / "events.csv")
s = bin_series(attempt_table(load_log(run / "events.csv")), float(T), 1.0, 1.0)
t = s.t.to_numpy()[:T]
arr_tot = np.bincount(np.floor(ev.loc[ev.type == "arrive", "t"]).astype(int), minlength=T)[:T]
adm = np.sort(ev.loc[ev.type == "admit", "t"].values)
gone = np.sort(ev.loc[ev.type.isin(["start", "drop"]), "t"].values)
tq = np.arange(0, T, 1.0)
queue = np.searchsorted(adm, tq, "right") - np.searchsorted(gone, tq, "right")
sm = lambda x: pd.Series(np.asarray(x, float)).rolling(5, center=True, min_periods=1).mean().to_numpy()

mpl.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
                     "legend.fontsize": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "savefig.bbox": "standard"})
c_orig, c_tot, c_gp = "#7f7f7f", "#d55e00", "#0072b2"
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(4.80, 1.38), gridspec_kw=dict(width_ratios=[1.55, 1], wspace=0.40))
fig.subplots_adjust(top=0.80, bottom=0.28, left=0.105, right=0.965)
for ax in (ax1, ax2):
    ax.set_xlim(0, T); ax.set_xticks([0, 100, 200, 300]); ax.set_xlabel("Time (s)", labelpad=1)
ax1.plot(t, sm(arr_tot), color=c_tot, lw=0.9)
ax1.plot(t, sm(s.arr_orig[:T]), color=c_orig, lw=0.9)
ax1.plot(t, sm(s.goodput[:T]), color=c_gp, lw=1.1)
ax1.set_ylabel("req/s", labelpad=1); ax1.set_ylim(0, 900); ax1.set_yticks([0, 400, 800])
ax1.plot([60, 70], [865, 865], color="k", lw=2.0, solid_capstyle="butt")
ax1.text(74, 865, "trigger", va="center", ha="left", fontsize=8)
ax2.plot(tq, queue / 1000, color="k", lw=1.0)
ax2.set_ylabel("queue (k)", labelpad=1); ax2.set_ylim(0, 55); ax2.set_yticks([0, 25, 50])
fig.legend([Line2D([], [], color=c, lw=w) for c, w in ((c_orig, 1), (c_tot, 1), (c_gp, 1.2))],
           ["original load", "total load", "goodput"], loc="upper left", bbox_to_anchor=(0.10, 1.0), ncol=3,
           frameon=False, handlelength=1.4, columnspacing=1.0, borderaxespad=0.1)
fig.savefig(out)
print("saved", out)
