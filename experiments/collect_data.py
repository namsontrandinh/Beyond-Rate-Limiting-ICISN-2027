"""Phase D: collect offline RL data with noisy conventional controllers (behaviour policy pi_beta).

  python experiments/collect_data.py --seeds 10 --eps 0.1 0.2 --out results/datasets/d_main.npz
  python experiments/collect_data.py --lam-only --seeds 10 --out results/datasets/d_lam.npz   # for B6

Decisions 01/12 (items 6a-6c) built in: eps-uniform noise (--eps-uniform, default 0.1) on top of the
neighbour noise; a 'random-hold' behaviour; every behaviour runs under protocol P (from t = 0) and
protocol E (pure B0 until t_on = first meta = 1, then the behaviour with its noise), so the data hold
stuck states; --lam-only collects the lambda-only dataset (theta = inf, FIFO everywhere) for B6.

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

from common import CALIB_FILE, ROOT, escape_t_on, mu0, scenario, service, train_seed
from controllers import AIMD, Delayed, Fixed, grid_controls
from controllers.rl import LAM_ONLY, N_ACTIONS, Featurizer, GridBehavior, RandomHold
from metrics import LabelParams, meta_series
from sim.config import INF
from sim.engine import Simulator

TRAIN = ["S1", "S2", "S3", "S4", "S6", "S7"]

BEHAVIOURS = {
    # B1 / B4 as fixed by the C2 sweep at rho0 = 0.70 (protocol E: B1 = lam0.3, P: lam0.5; B4 = lam0.7_th0.5_LIFO)
    "B1_l0.3": lambda: Fixed(0.3, INF, "FIFO"),
    "B1_l0.5": lambda: Fixed(0.5, INF, "FIFO"),
    "B4_l0.7_th0.5_LIFO": lambda: Fixed(0.7, 0.5, "LIFO"),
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
    # 3 random-hold variants (~20 % of episodes): with eps-uniform 0.1 alone each action gets ~0.18 %,
    # below the 0.5 % coverage target of item 6b; 0.1 + 0.9 * 0.21 ~ 0.29 uniform mass -> ~0.53 % each
    "RH": lambda: RandomHold(),
    "RH_short": lambda: RandomHold(hold=(5.0, 10.0)),
    "RH_long": lambda: RandomHold(hold=(20.0, 40.0)),
}
# lambda-only behaviours for the B6 dataset (B1 and B2 variants with theta = inf, FIFO; AIMD already is)
LAM_BEHAVIOURS = {
    "B1_l0.3": BEHAVIOURS["B1_l0.3"], "B1_l0.5": BEHAVIOURS["B1_l0.5"],
    "B1_l0.7": BEHAVIOURS["B1_l0.7"], "B1_l0.9": BEHAVIOURS["B1_l0.9"], "B1_l1.1": BEHAVIOURS["B1_l1.1"],
    "B2_a05_b7": BEHAVIOURS["B2_a05_b7"], "B2_a03_b5": BEHAVIOURS["B2_a03_b5"],
    "B2_a10_b8": BEHAVIOURS["B2_a10_b8"],
    "RH_lam": lambda: RandomHold(lam_only=True),
}


def meta_per_step(tr: pd.DataFrame, mu: float, p: LabelParams = LabelParams()) -> np.ndarray:
    """meta label of the state at each epoch t_n, from the trace (no log needed): the 1-s windows
    (t_n - 1, t_n] are summed into delta-bins, then the label rule of metrics.meta_series is applied;
    epoch t_n gets meta at the grid point floor(t_n / delta) * delta (the latest label known at t_n)."""
    t = tr["t"].to_numpy()
    b = np.floor((t - 1e-9) / p.delta).astype(int)          # window (t-1, t] lies in bin b
    nb = int(b.max()) + 1
    s = pd.DataFrame({"arr_orig": np.bincount(b, tr["arr_orig_rate"].to_numpy(), nb),
                      "goodput": np.bincount(b, tr["goodput_rate"].to_numpy(), nb)})
    m = meta_series(s, mu, p)
    j = np.minimum(np.floor(t / p.delta + 1e-9).astype(int), nb - 1)
    return m[j].astype(np.int8)


def t_on_job(args):
    scen, seed, mu, bucket = args
    return (scen, seed), escape_t_on(scenario(scen), service(), mu, seed, bucket_s=bucket)


def episode(args):
    scen, beh, eps, seed, mu, bucket, eps_u, lam_only, proto, t_on, S0 = args
    sc = scenario(scen)
    table = LAM_BEHAVIOURS if lam_only else BEHAVIOURS
    inner = table[beh]()
    if isinstance(inner, RandomHold):
        inner.rng = np.random.default_rng(seed + 104729)
    if proto == "E":
        inner = Delayed(inner, t_on)
    ctrl = GridBehavior(inner, eps, seed + 7919, eps_uniform=eps_u, lam_only=lam_only,
                        t_from=t_on if proto == "E" else 0.0)
    r = Simulator(sc, service(), mu, ctrl, seed, record_log=False).run(bucket_s=bucket)
    tr = r.trace
    n = int((tr["t"] <= sc.T + 1e-9).sum())          # epochs t_1..t_n <= T
    feat = Featurizer(mu, sc.client.timeout, S0)
    rows = tr.iloc[:n].to_dict("records")
    obs = np.stack([feat(o) for o in rows])
    acts = np.asarray(ctrl.actions[:n], dtype=np.int64)
    good = tr["goodput_rate"].to_numpy()
    # reward for the action taken at t_k is the goodput observed in the next window
    rew = np.array([good[k + 1] / mu if k + 1 < len(good) else 0.0 for k in range(n)], dtype=np.float32)
    steps = n - 1                                      # drop the last epoch (its window ends after T)
    meta = meta_per_step(tr.iloc[:n], mu)
    return {"obs": obs[:steps], "act": acts[:steps], "rew": rew[:steps], "meta_flag": meta[:steps],
            "meta": {"scenario": scen, "behaviour": beh, "eps": eps, "eps_uniform": eps_u, "protocol": proto,
                     "t_on": t_on if proto == "E" else 0.0, "lam_only": lam_only, "seed": seed, "steps": steps,
                     "return": float(rew[:steps].sum())}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--seed-start", type=int, default=0, help="first train-seed index (to add seeds later)")
    ap.add_argument("--eps", type=float, nargs="+", default=[0.1, 0.2])
    ap.add_argument("--scenarios", nargs="+", default=TRAIN)
    ap.add_argument("--behaviours", nargs="+", default=None, help="default: all of the chosen table")
    ap.add_argument("--bucket", type=float, default=1.0)
    ap.add_argument("--eps-uniform", type=float, default=0.2)   # item 6b says 0.1; 0.2 needed to reach the 0.5 % coverage target (protocol E episodes are pure B0 until t_on)
    ap.add_argument("--protocols", nargs="+", default=["P", "E"])
    ap.add_argument("--lam-only", action="store_true", help="lambda-only dataset for B6")
    ap.add_argument("--procs", type=int, default=None)
    ap.add_argument("--out", default=str(ROOT / "results" / "datasets" / "d_main.npz"))
    a = ap.parse_args()
    mu = mu0()
    behs = a.behaviours or list(LAM_BEHAVIOURS if a.lam_only else BEHAVIOURS)
    S0 = json.loads(CALIB_FILE.read_text())["S0_service_median_s"]
    pairs = [(s, train_seed(s, i)) for s in a.scenarios for i in range(a.seed_start, a.seed_start + a.seeds)]
    tons = {}
    if "E" in a.protocols:
        with Pool(a.procs) as pool:
            tons = {k: v[0] for k, v in pool.map(t_on_job, [(s, sd, mu, a.bucket) for s, sd in pairs])}
    jobs = [(s, b, e, sd, mu, a.bucket, a.eps_uniform, a.lam_only, pr, tons.get((s, sd), 0.0), S0)
            for s, sd in pairs for b in behs for e in a.eps for pr in a.protocols]
    print(f"{len(jobs)} episodes")
    with Pool(a.procs) as pool:
        eps_ = pool.map(episode, jobs, chunksize=2)
    obs = np.concatenate([e["obs"] for e in eps_])
    act = np.concatenate([e["act"] for e in eps_])
    rew = np.concatenate([e["rew"] for e in eps_])
    metaf = np.concatenate([e["meta_flag"] for e in eps_])
    epi = np.concatenate([np.full(e["meta"]["steps"], i, dtype=np.int32) for i, e in enumerate(eps_)])
    timeouts = np.concatenate([np.eye(1, e["meta"]["steps"], e["meta"]["steps"] - 1, dtype=np.float32)[0]
                               for e in eps_])
    terminals = np.zeros_like(timeouts)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, observations=obs, actions=act, rewards=rew, terminals=terminals,
                        timeouts=timeouts, meta_flag=metaf, episode=epi)
    for e in eps_:
        e["meta"]["meta_share"] = float(e["meta_flag"].mean())
    meta = pd.DataFrame([e["meta"] for e in eps_])
    meta.to_csv(out.with_suffix(".episodes.csv"), index=False)
    cov = np.bincount(act, minlength=N_ACTIONS)
    names = ["_".join(map(str, g)) for g in grid_controls()]
    pd.DataFrame({"action": range(N_ACTIONS), "config": names, "count": cov}) \
        .to_csv(out.with_suffix(".coverage.csv"), index=False)
    out.with_suffix(".meta.json").write_text(json.dumps(
        {"mu0": mu, "bucket_s": a.bucket, "eps": a.eps, "eps_uniform": a.eps_uniform, "protocols": a.protocols,
         "lam_only": a.lam_only, "seeds": a.seeds, "seed_start": a.seed_start, "S0": S0,
         "feature_names": Featurizer.names(), "meta_share": float(metaf.mean()), "scenarios": a.scenarios, "behaviours": behs, "n_transitions": int(len(act)), "obs_dim": int(obs.shape[1])}, indent=1))
    allowed = LAM_ONLY if a.lam_only else list(range(N_ACTIONS))
    share = cov[allowed] / max(len(act), 1)
    print(f"transitions={len(act)} obs_dim={obs.shape[1]}  allowed actions never seen: "
          f"{int((cov[allowed] == 0).sum())}/{len(allowed)}  min share {share.min():.4f} "
          f"(target >= 0.005: {'OK' if share.min() >= 0.005 else 'NOT MET'})")
    print(f"share of transitions with meta = 1: {metaf.mean():.3f} "
          f"(target >= 0.20: {'OK' if metaf.mean() >= 0.20 else 'NOT MET'})")


if __name__ == "__main__":
    main()
