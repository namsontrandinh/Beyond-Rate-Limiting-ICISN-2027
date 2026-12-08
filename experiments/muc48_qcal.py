"""Decision 48.5, dataset part: Q(o, u) of the alpha = 0.5 models (u = the logged action) against the Monte Carlo
return in the log, split by the label meta = 0 / 1. CQL on d_main, CQL-Rate (B6) on d_lam.

Episodes in the dataset are 299 steps and end by truncation (timeout), so the plain MC return G_trunc is cut at the
episode end. G_corr adds the model's own tail estimate: G_corr(t) = G_trunc(t) + gamma^(steps left) * Q(o_last, u_last).
Also reported on the first half of each episode only (>= 150 steps left, gamma^150 = 0.22), where the tail matters less.
A random subsample of transitions is scored (seed 48); all episode-last transitions are scored for the tail.

  python experiments/muc48_qcal.py [--n 100000]   # -> results/phaseD/muc48_5_qcal_dataset.csv
"""
import argparse

import d3rlpy
import numpy as np
import pandas as pd
import torch

from common import ROOT

GAMMA = 0.99
M = ROOT / "results/models_colab/models"


def mc_returns(r, ep):
    g = np.zeros_like(r, dtype=np.float64)
    left = np.zeros(len(r), dtype=np.int64)
    acc, n = 0.0, 0
    for i in range(len(r) - 1, -1, -1):
        if i == len(r) - 1 or ep[i + 1] != ep[i]:
            acc, n = 0.0, 0
        acc = r[i] + GAMMA * acc; n += 1
        g[i], left[i] = acc, n
    return g, left


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100000)
    a = ap.parse_args()
    torch.set_num_threads(2)
    rows = []
    for data, pre in (("d_main", "cql_a0.5"), ("d_lam", "b6_a0.5")):
        z = np.load(ROOT / f"results/datasets/{data}.npz")
        obs, act, rew, ep, meta = z["observations"], z["actions"], z["rewards"], z["episode"], z["meta_flag"]
        g, left = mc_returns(rew.astype(np.float64), ep)
        last = np.nonzero(np.r_[ep[1:] != ep[:-1], True])[0]        # last transition of each episode
        last_of = np.searchsorted(last, np.arange(len(ep)))            # index into `last` for every transition
        idx = np.sort(np.random.default_rng(48).choice(len(ep), min(a.n, len(ep)), replace=False))
        for s in range(3):
            name = f"{pre}_s{s}"
            algo = d3rlpy.load_learnable(str(M / f"{name}.d3"), device="cpu")
            q = lambda i: np.concatenate([algo.predict_value(obs[i[k:k + 8192]], act[i[k:k + 8192]])
                                          for k in range(0, len(i), 8192)])
            q_last = q(last)
            qi = q(idx)
            corr = g[idx] + GAMMA ** left[idx] * q_last[last_of[idx]]
            for part, m in (("all", np.ones(len(idx), bool)), ("first_half", left[idx] >= 150)):
                for mv in (0, 1, "all"):
                    sel = m & ((meta[idx] == mv) if mv != "all" else True)
                    if sel.sum() < 2:
                        continue
                    rows.append(dict(model=name, data=data, part=part, meta=mv, n=int(sel.sum()),
                                     Q_mean=qi[sel].mean(), G_trunc_mean=g[idx][sel].mean(),
                                     G_corr_mean=corr[sel].mean(), ratio_Q_over_Gcorr=qi[sel].mean() / corr[sel].mean(),
                                     ratio_Q_over_Gtrunc=qi[sel].mean() / g[idx][sel].mean(),
                                     corr_Q_Gtrunc=np.corrcoef(qi[sel], g[idx][sel])[0, 1],
                                     share_Q_below_Gcorr=float((qi[sel] < corr[sel]).mean())))
            print(name, "done", flush=True)
    df = pd.DataFrame(rows)
    out = ROOT / "results/phaseD/muc48_5_qcal_dataset.csv"
    df.to_csv(out, index=False)
    print(df[df.part == "first_half"].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
