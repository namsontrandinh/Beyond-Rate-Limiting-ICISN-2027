"""Decision 48.2-48.4 (simulator, protocol E, from existing logs only; no retraining, alpha = 0.5 kept):
48.4 online evaluation budget, 48.2 D4RL-style normalized score (NoControl = 0, per-scenario Oracle = 100),
48.3 stratified bootstrap 95% CI (10,000 resamples, seed 48) for the mean and IQM over the 6 training scenarios.

  python experiments/muc48_scores.py    # -> results/phaseD/muc48_4_online_budget.csv, muc48_2_*.csv, muc48_3_bootstrap_ci.csv
"""
import numpy as np
import pandas as pd

from common import ROOT

R = ROOT / "results"; OUT = R / "phaseD"; OUT.mkdir(exist_ok=True)
E = pd.read_csv(R / "sweep_C2_E.csv"); P = pd.read_csv(R / "sweep_C2_P.csv")
ev = pd.read_csv(R / "D/eval_test.csv"); ev = ev[ev.protocol == "E"]
vm = pd.read_csv(R / "D/eval_val_models.csv"); vmb = pd.read_csv(R / "D/eval_val_models_bugD1.csv")
vtp = pd.read_csv(R / "D/eval_val.csv")
TRAIN = ["S1", "S2", "S3", "S4", "S6", "S7"]; ORDER = TRAIN + ["S5"]


def seeds(df):
    return f"{df.seed.min()}..{df.seed.max()} ({df.groupby('scenario').seed.nunique().iloc[0]}/scenario)"


# 48.4
bud = [("alpha/model selection CQL (4 alpha x 3 train seeds), val seeds", len(vm[vm.controller.str.startswith("cql")]), vm.scenario.nunique(), seeds(vm)),
       ("alpha/model selection CQL-Rate B6 (4 alpha x 3)", len(vm[vm.controller.str.startswith("b6")]), vm.scenario.nunique(), seeds(vm)),
       ("BC B7 (3 train seeds, no hyper-parameter choice)", len(vm[vm.controller.str.startswith("b7")]), vm.scenario.nunique(), seeds(vm)),
       ("same 27 models, run with bug D-1 (discarded, before fix)", len(vmb), vmb.scenario.nunique(), seeds(vmb)),
       ("two-phase variant choice (2 variants)", len(vtp), vtp.scenario.nunique(), seeds(vtp)),
       ("sweep C2 protocol E (55 configs): picks B1 lambda, B3 lambda, B4, B5 (TEST seeds)", len(E), E.scenario.nunique(), seeds(E)),
       ("sweep C2 protocol P (55 configs)", len(P), P.scenario.nunique(), seeds(P))]
b = pd.DataFrame(bud, columns=["purpose", "episodes", "scenarios", "seeds"])
b.to_csv(OUT / "muc48_4_online_budget.csv", index=False); print(b.to_string(index=False))

# 48.2
mg = E[E.config.str.startswith("lam")].groupby(["scenario", "config"]).G.mean()
b5 = mg.groupby(level=0).idxmax().map(lambda x: x[1])
b3 = E[E.config.str.endswith("_th1_ORIG") & E.scenario.isin(TRAIN)].groupby("config").G.mean().idxmax()
b0 = E[E.config == "laminf_thinf_FIFO"].groupby("scenario").G_frac.mean()
or5 = pd.Series({s: E[(E.config == b5[s]) & (E.scenario == s)].G_frac.mean() for s in ORDER})


def sweep_runs(cfg, name):
    d = E[E.config == cfg][["scenario", "seed", "G_frac"]].copy(); d["controller"] = name; d["train_seed"] = 0
    return d


parts = [sweep_runs("lam0.3_thinf_FIFO", "B1"), sweep_runs(b3, "B3"), sweep_runs("lam0.7_th0.5_LIFO", "B4")]
for c, n in {"B2": "B2", "TP_0.6x40": "TwoPhase"}.items():
    d = ev[ev.controller == c][["scenario", "seed", "G_frac"]].copy(); d["controller"] = n; d["train_seed"] = 0; parts.append(d)
for pre, n in [("cql_a0.5", "CQL"), ("b6_a0.5", "B6"), ("b7", "B7")]:
    d = ev[ev.controller.str.startswith(pre)][["scenario", "seed", "G_frac", "controller"]].copy()
    d["train_seed"] = d.controller.str[-1].astype(int); d["controller"] = n; parts.append(d)
runs = pd.concat(parts, ignore_index=True)
runs["score"] = 100 * (runs.G_frac - runs.scenario.map(b0)) / (runs.scenario.map(or5) - runs.scenario.map(b0))
runs.to_csv(OUT / "muc48_2_runs_scores.csv", index=False)
NAMES = ["B1", "B2", "B3", "B4", "TwoPhase", "CQL", "B6", "B7"]
tab = runs.groupby(["controller", "scenario"]).score.mean().unstack().reindex(index=NAMES, columns=ORDER)
tab.round(1).to_csv(OUT / "muc48_2_normalized_score.csv"); print("B3 =", b3); print(tab.round(1))


# 48.3
def iqm(x):
    x = np.sort(x); n = len(x)
    return x[int(np.floor(0.25 * n)):int(np.ceil(0.75 * n))].mean()


B, SEED, rows = 10000, 48, []
q = lambda a: (np.percentile(a, 2.5), np.percentile(a, 97.5))
for c in ["CQL", "B6", "B7", "B2", "B4"]:
    d = runs[runs.controller == c]; g = {s: d[d.scenario == s].score.values for s in ORDER}
    rng = np.random.default_rng(SEED)
    bm, bi, bs = np.empty(B), np.empty(B), {s: np.empty(B) for s in ORDER}
    for i in range(B):
        smp = {s: rng.choice(v, len(v), replace=True) for s, v in g.items()}
        for s in ORDER: bs[s][i] = smp[s].mean()
        bm[i] = np.mean([bs[s][i] for s in TRAIN]); bi[i] = iqm(np.concatenate([smp[s] for s in TRAIN]))
    n = len(g["S1"])
    rows.append(dict(controller=c, stat="mean_6train", point=np.mean([g[s].mean() for s in TRAIN]), lo=q(bm)[0], hi=q(bm)[1], n_runs_per_scenario=n))
    rows.append(dict(controller=c, stat="IQM_6train", point=iqm(np.concatenate([g[s] for s in TRAIN])), lo=q(bi)[0], hi=q(bi)[1], n_runs_per_scenario=n))
    for s in ORDER:
        rows.append(dict(controller=c, stat=f"mean_{s}", point=g[s].mean(), lo=q(bs[s])[0], hi=q(bs[s])[1], n_runs_per_scenario=len(g[s])))
ci = pd.DataFrame(rows); ci.to_csv(OUT / "muc48_3_bootstrap_ci.csv", index=False)
print(ci[ci.stat.isin(["mean_6train", "IQM_6train"])].round(1).to_string(index=False))
