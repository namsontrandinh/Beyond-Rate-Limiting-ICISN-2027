"""Decision 52: re-read existing data (no new simulation) to check numbers used in the paper.
  52.1 escapes of every fixed lambda (theta = inf, FIFO), protocol E, sweep C2, per scenario
  52.2 AIMD (B2), protocol E: escapes / 20, escape time, G_frac per scenario
  52.3 JVM runs removed by the validity rule (decision 32) in E2, E3, E4, per configuration
  52.4 main dataset, meta = 1 transitions: share of (0.7 mu0, d/2, LIFO) and of all actions with theta < inf and LIFO

  python experiments/muc52_check.py   # -> results/phaseD/muc52_*.csv
"""
import numpy as np
import pandas as pd

from common import ROOT
from controllers.rl import GRID

R, OUT = ROOT / "results", ROOT / "results/phaseD"
ORDER = ["S1", "S2", "S3", "S4", "S6", "S7", "S5"]
pd.set_option("display.width", 250)
E = pd.read_csv(R / "sweep_C2_E.csv")

# 52.1
lam = E[E.config.str.endswith("_thinf_FIFO")]
g = lam.groupby(["config", "scenario"])
t1 = pd.DataFrame({"escaped": g.recovered.sum(), "n": g.size(),
                   "escape_time_mean": g.recovery_time.apply(lambda x: x[np.isfinite(x)].mean()),
                   "G_frac_mean": g.G_frac.mean()}).reset_index()
t1.to_csv(OUT / "muc52_1_fixed_lambda_escapes.csv", index=False)
print("52.1 escapes / 20\n", t1.pivot(index="config", columns="scenario", values="escaped")[ORDER])
print(t1[t1.escaped > 0].round(2).to_string(index=False))

# 52.2 (sweep C2 and the test-evaluation table, which must agree)
a = E[E.config == "B2_AIMD"]
ev = pd.read_csv(R / "D/eval_test.csv"); ev = ev[(ev.protocol == "E") & (ev.controller == "B2")]
rows = []
for s in ORDER:
    for src, d in (("sweep_C2_E", a[a.scenario == s]), ("eval_test", ev[ev.scenario == s])):
        rt = d.recovery_time[np.isfinite(d.recovery_time)]
        rows.append(dict(scenario=s, source=src, escaped=int(d.recovered.sum()), n=len(d),
                         escape_time_mean=rt.mean(), escape_time_median=rt.median(), escape_time_min=rt.min(),
                         escape_time_max=rt.max(), G_frac_mean=d.G_frac.mean()))
t2 = pd.DataFrame(rows)
t2.to_csv(OUT / "muc52_2_aimd.csv", index=False)
print("52.2\n", t2.round(3).to_string(index=False))

# 52.3
rows = []
for exp, f in (("E2", "e2_jvm_metrics.csv"), ("E3", "e3_jvm_metrics.csv"), ("E4", "e4_s4_jvm_metrics.csv")):
    d = pd.read_csv(R / "phaseE" / f)
    if "cfg" not in d:
        d["cfg"] = d.run.str.split("_", n=1).str[1].str.rsplit("_s", n=1).str[0]
    for c, dc in d.groupby("cfg"):
        rows.append(dict(exp=exp, cfg=c, runs=len(dc), invalid=int((~dc.valid.astype(bool)).sum()),
                         pre_gp_frac_min=dc.pre_gp_frac.min(), pre_meta_points_max=dc.pre_meta_points.max()))
t3 = pd.DataFrame(rows)
t3.to_csv(OUT / "muc52_3_jvm_validity.csv", index=False)
print("52.3\n", t3.round(3).to_string(index=False))

# 52.4
z = np.load(R / "datasets/d_main.npz")
m = z["meta_flag"] == 1
acts = z["actions"][m]
G = np.array(GRID, dtype=object)
lamv, thv, pv = G[acts, 0].astype(float), G[acts, 1].astype(float), G[acts, 2]
best = (np.isclose(lamv, 0.7)) & (np.isclose(thv, 0.5)) & (pv == "LIFO")
lifo_th = np.isfinite(thv) & (pv == "LIFO")
rows = [dict(subset="meta=1 transitions", n=int(m.sum()), share_best=best.mean(), n_best=int(best.sum()),
             share_theta_finite_LIFO=lifo_th.mean(), n_theta_finite_LIFO=int(lifo_th.sum()),
             share_theta_finite=np.isfinite(thv).mean(), share_LIFO=(pv == "LIFO").mean())]
a0 = z["actions"]
G0 = G[a0]
rows.append(dict(subset="all transitions", n=len(a0),
                 share_best=float(((G0[:, 0].astype(float) == 0.7) & (G0[:, 1].astype(float) == 0.5) & (G0[:, 2] == "LIFO")).mean()),
                 share_theta_finite_LIFO=float((np.isfinite(G0[:, 1].astype(float)) & (G0[:, 2] == "LIFO")).mean())))
# share of meta = 1 transitions by behaviour family (episode -> behaviour)
epi = pd.read_csv(R / "datasets/d_main.episodes.csv")
beh = epi.behaviour.to_numpy()[z["episode"][m]]
fam = pd.Series(beh).str.split("_").str[0]
t4 = pd.DataFrame(rows)
t4.to_csv(OUT / "muc52_4_dataset_actions.csv", index=False)
print("52.4\n", t4.round(4).to_string(index=False))
bb = pd.DataFrame({"beh": beh, "best": best, "lifo_th": lifo_th})
tb = bb.groupby("beh").agg(n=("best", "size"), best=("best", "sum"), lifo_th=("lifo_th", "sum")).sort_values("n", ascending=False)
tb.to_csv(OUT / "muc52_4_meta1_by_behaviour.csv")
print(tb.head(15))
