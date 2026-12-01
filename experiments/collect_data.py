"""Phase D: collect offline RL data with noisy conventional controllers (behaviour policy pi_beta).

  python experiments/collect_data.py --seeds 10 --eps 0.1 0.2 --out results/datasets/d_main.npz

Behaviours [PROPOSED until B1/B4 are fixed by the phase C sweep]: B1-like lambda-only fixed configs,
B2 AIMD with several parameter sets, B3-like (theta=d, ORIG), B4-like 3-variable configs. All are
snapped to the 54-action grid; with prob eps an action is replaced by a random grid neighbour.
Transition n: s_n = features of the window ending at t_n, a_n = action chosen at t_n,
r_n = goodput in [t_n, t_{n+1}) / mu0, last step of an episode (t_{n+1} = T) is a timeout.
Prints action coverage (how often each of the 54 actions appears).
"""
from __future__ import annotations

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from common import ROOT, mu0, scenario, service
from controllers import AIMD, Fixed, grid_controls
from controllers.rl import N_ACTIONS, Featurizer, GridBehavior
from sim.config import INF
from sim.engine import Simulator

TRAIN = ["S1", "S2", "S3", "S4", "S6"]

BEHAVIOURS = {
    "B1_l0.7": lambda: Fixed(0.7, INF, "FIFO"),
    "B1_l0.9": lambda: Fixed(0.9, INF, "FIFO"),
    "B1_l1.1": lambda: Fixed(1.1, INF, "FIFO"),
    "B2_a05_b7": lambda: AIMD(alpha=0.05, beta=0.7),
    "B2_a03_b5": lambda: AIMD(alpha=0.03, beta=0.5),
    "B2_a10_b8": lambda: AIMD(alpha=0.10, beta=0.8),
    "B3_l0.9": lambda: Fixed(0.9, 1.0, "ORIG"),
    "B3_l1.1": lambda: Fixed(1.1, 1.0, "ORIG"),
    "B4_l1.1_th0.5_LIFO": lambda: Fixed(1.1, 0.5, "LIFO"),
    "B4_linf_th0.5_LIFO": lambda: Fixed(INF, 0.5, "LIFO"),
    "B4_l0.9_th0.5_ORIG": lambda: Fixed(0.9, 0.5, "ORIG"),
}


def episode(args):
    scen, beh, eps, seed, mu, bucket = args
    sc = scenario(scen)
    ctrl = GridBehavior(BEHAVIOURS[beh](), eps, seed + 7919)
    r = Simulator(sc, service(), mu, ctrl, seed, record_log=False).run(bucket_s=bucket)
    tr = r.trace
    n = int((tr["t"] <= sc.T + 1e-9).sum())          # epochs t_1..t_n <= T
    feat = Featurizer(mu, sc.client.timeout)
    rows = tr.iloc[:n].to_dict("records")
    obs = np.stack([feat(o) for o in rows])
    acts = np.asarray(ctrl.actions[:n], dtype=np.int64)
    good = tr["goodput_rate"].to_numpy()
    # reward for the action taken at t_k is the goodput observed in the next window
    rew = np.array([good[k + 1] / mu if k + 1 < len(good) else 0.0 for k in range(n)], dtype=np.float32)
    steps = n - 1                                      # drop the last epoch (its window ends after T)
    return {"obs": obs[:steps], "act": acts[:steps], "rew": rew[:steps],
            "meta": {"scenario": scen, "behaviour": beh, "eps": eps, "seed": seed, "steps": steps,
                     "return": float(rew[:steps].sum())}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--eps", type=float, nargs="+", default=[0.1, 0.2])
    ap.add_argument("--scenarios", nargs="+", default=TRAIN)
    ap.add_argument("--behaviours", nargs="+", default=list(BEHAVIOURS))
    ap.add_argument("--bucket", type=float, default=0.1)
    ap.add_argument("--out", default=str(ROOT / "results" / "datasets" / "d_main.npz"))
    a = ap.parse_args()
    mu = mu0()
    jobs = [(s, b, e, 200000 + 1000 * si + i, mu, a.bucket)
            for si, s in enumerate(a.scenarios) for b in a.behaviours for e in a.eps for i in range(a.seeds)]
    print(f"{len(jobs)} episodes")
    with Pool() as pool:
        eps_ = pool.map(episode, jobs, chunksize=2)
    obs = np.concatenate([e["obs"] for e in eps_])
    act = np.concatenate([e["act"] for e in eps_])
    rew = np.concatenate([e["rew"] for e in eps_])
    timeouts = np.concatenate([np.eye(1, e["meta"]["steps"], e["meta"]["steps"] - 1, dtype=np.float32)[0]
                               for e in eps_])
    terminals = np.zeros_like(timeouts)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, observations=obs, actions=act, rewards=rew, terminals=terminals,
                        timeouts=timeouts)
    meta = pd.DataFrame([e["meta"] for e in eps_])
    meta.to_csv(out.with_suffix(".episodes.csv"), index=False)
    cov = np.bincount(act, minlength=N_ACTIONS)
    names = ["_".join(map(str, g)) for g in grid_controls()]
    pd.DataFrame({"action": range(N_ACTIONS), "config": names, "count": cov}) \
        .to_csv(out.with_suffix(".coverage.csv"), index=False)
    out.with_suffix(".meta.json").write_text(json.dumps(
        {"mu0": mu, "bucket_s": a.bucket, "eps": a.eps, "seeds": a.seeds, "scenarios": a.scenarios,
         "behaviours": a.behaviours, "n_transitions": int(len(act)), "obs_dim": int(obs.shape[1])}, indent=1))
    print(f"transitions={len(act)} obs_dim={obs.shape[1]}  actions never seen: {(cov == 0).sum()}/54  "
          f"min/median/max count: {cov.min()}/{int(np.median(cov))}/{cov.max()}")


if __name__ == "__main__":
    main()
