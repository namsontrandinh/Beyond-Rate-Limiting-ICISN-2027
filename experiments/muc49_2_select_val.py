"""Decision 49.2: choose the fixed baselines on VALIDATION seeds with the old rules and compare with the paper's
(test-seed) choice. Rules (mean G over the 6 training scenarios, protocol E):
  B1 RateOnly : best lambda among lam*_thinf_FIFO;  B3 DropOrig: best lambda among lam*_th1_ORIG;
  B4 BestFixed: best of all 54 fixed configurations.  B5 (Oracle) stays chosen on test seeds (upper reference).

  python experiments/sweep.py --protocol E --split val --seeds 10 --scenarios S1 S2 S3 S4 S6 S7 \
      --out results/phaseD/muc49_2_sweep_val_E.csv
  python experiments/muc49_2_select_val.py      # -> results/phaseD/muc49_2_selection.csv
"""
import pandas as pd

from common import ROOT

TRAIN = ["S1", "S2", "S3", "S4", "S6", "S7"]
rows = []
for split, f in (("test", ROOT / "results/sweep_C2_E.csv"), ("val", ROOT / "results/phaseD/muc49_2_sweep_val_E.csv")):
    E = pd.read_csv(f)
    E = E[E.scenario.isin(TRAIN) & E.config.str.startswith("lam")]
    g = E.groupby("config").G.mean().sort_values(ascending=False)
    for base, mask in (("B1", g.index.str.endswith("_thinf_FIFO")), ("B3", g.index.str.endswith("_th1_ORIG")),
                       ("B4", slice(None))):
        gg = g[mask]
        rows.append(dict(split=split, baseline=base, chosen=gg.index[0], G_mean=gg.iloc[0],
                         runner_up=gg.index[1], G_runner_up=gg.iloc[1], margin=gg.iloc[0] - gg.iloc[1],
                         n_episodes=int(E.shape[0]), seeds_per_scenario=int(E.groupby("scenario").seed.nunique().iloc[0])))
df = pd.DataFrame(rows)
df.to_csv(ROOT / "results/phaseD/muc49_2_selection.csv", index=False)
print(df.round(3).to_string(index=False))
v = pd.read_csv(ROOT / "results/phaseD/muc49_2_sweep_val_E.csv")
v = v[v.scenario.isin(TRAIN) & v.config.str.startswith("lam")]
print(v.groupby("config").G.mean().sort_values(ascending=False).head(8).round(2))
