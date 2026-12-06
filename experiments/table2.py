"""Table 2 of the paper (simulator, protocol E, mean G_frac over 20 test seeds per scenario):
B1 (RateOnly, lam 0.3), B2 (AIMD), B3 (DropOrig: theta = d, ORIG, best lambda over the training scenarios),
B4 (BestFixed), B4/B5 (BestFixed / per-scenario Oracle, on G) and the two-phase reference; plus the
B4 escape check (escaped / 20, median time to escape).

  python experiments/table2.py      # needs results/sweep_C2_E.csv and results/D/eval_test.csv
"""
import pandas as pd

from common import ROOT

TRAIN = ["S1", "S2", "S3", "S4", "S6", "S7"]
ORDER = TRAIN + ["S5"]
E = pd.read_csv(ROOT / "results/sweep_C2_E.csv")
ev = pd.read_csv(ROOT / "results/D/eval_test.csv")
ev = ev[ev.protocol == "E"]
b3 = (E[E.config.str.endswith("_th1_ORIG") & E.scenario.isin(TRAIN)].groupby("config").G.mean().idxmax())
pv = lambda cfg: E[E.config == cfg].groupby("scenario").G_frac.mean().reindex(ORDER)
G = lambda cfg, s: E[(E.config == cfg) & (E.scenario == s)].G.mean()
mg = E[E.config.str.startswith("lam")].groupby(["scenario", "config"]).G.mean()
b5 = mg.groupby(level=0).idxmax().map(lambda x: x[1])
t = pd.DataFrame({"B1": pv("lam0.3_thinf_FIFO"),
                  "B2": ev[ev.controller == "B2"].groupby("scenario").G_frac.mean().reindex(ORDER),
                  "B3": pv(b3), "B4": pv("lam0.7_th0.5_LIFO")})
t["B5_config"] = b5.reindex(ORDER)
t["B4/B5"] = [G("lam0.7_th0.5_LIFO", s) / G(b5[s], s) for s in ORDER]
t["two_phase"] = ev[ev.controller == "TP_0.6x40"].groupby("scenario").G_frac.mean().reindex(ORDER)
t["two_phase_minus_B4_pp"] = (t.two_phase - t.B4) * 100
b4 = E[E.config == "lam0.7_th0.5_LIFO"].groupby("scenario")
t["B4_escaped_of_20"] = b4.recovered.sum().reindex(ORDER)
t["B4_escape_median_s"] = b4.recovery_time.median().reindex(ORDER)
print(f"B3 = {b3} (best theta=d, ORIG lambda over the training scenarios)")
print(t.round(3).to_string())
t.round(4).to_csv(ROOT / "results/D/table2.csv")
