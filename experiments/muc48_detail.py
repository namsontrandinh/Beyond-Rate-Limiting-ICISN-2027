"""Decision 48.1 / 48.5 / 48.6 / 49.3: re-run the protocol-E test episodes of the paper controllers and keep
what the per-episode table (results/D/eval_test.csv) does not store. Same code path as evaluate.py
(Delayed + same seeds), so G_frac must match eval_test.csv exactly; the script checks it.
No training, alpha = 0.5 models of Table 4 only.

Per episode (-> results/phaseD/muc48_detail_episodes.csv):
  48.1  response time r = t_complete - t_arrive of attempts COMPLETED in [t_on, T): p50 / p99 of all of them,
        p99 of the useful ones (r <= d); n_completed
  48.5  learned models with a Q head (CQL, CQL-Rate): Q_hat = Q(o_ton, pi(o_ton)); G_gamma = sum_k gamma^k r_k
        with r_k = goodput in [t_on + k, t_on + k + 1) / mu0 up to T (episode truncated at 300 s);
        G_gamma_tail = same but the last step replaced by gamma^(K-1) * Q(o_last, a_last) (tail estimate)
Per decision step of the learned models (-> results/phaseD/muc48_detail_steps.csv.gz):
  48.6  t, action index, lambda/theta/policy, meta label at t (grid delta = 5 s, label in force at t)

  python experiments/muc48_detail.py [--procs 2] [--only CQL_s0 ...]
"""
from __future__ import annotations

import argparse
import json
import math
from multiprocessing import Pool

import numpy as np
import pandas as pd

from common import CALIB_FILE, ROOT, escape_t_on, make_controller, mu0, scenario, service, test_seed
from controllers import Delayed
from metrics import attempt_table, bin_series, episode_metrics
from metrics.core import LabelParams, meta_series
from sim.engine import Simulator

ALL = ["S1", "S2", "S3", "S4", "S6", "S5", "S7"]
GAMMA = 0.99
MODELS = ROOT / "results/models_colab/models"
CTRL = {"B1": ("fixed", (0.3, math.inf, "FIFO")), "B2": ("aimd", None), "B3": ("fixed", (0.7, 1.0, "ORIG")),
        "B4": ("fixed", (0.7, 0.5, "LIFO")), "TwoPhase": ("two_phase", (0.6, 40.0))}
for s in range(3):
    CTRL[f"CQL_s{s}"] = ("model", str(MODELS / f"cql_a0.5_s{s}.d3"))
    CTRL[f"B6_s{s}"] = ("model", str(MODELS / f"b6_a0.5_s{s}.d3"))
    CTRL[f"B7_s{s}"] = ("model", str(MODELS / f"b7_s{s}.d3"))
_ALGO = {}


def _controller(kind, arg, mu, S0):
    if kind == "model":
        import d3rlpy
        import torch
        from controllers.rl import LearnedPolicy
        torch.set_num_threads(1)
        if arg not in _ALGO:
            _ALGO[arg] = d3rlpy.load_learnable(arg, device="cpu")

        class Rec(LearnedPolicy):
            def reset(self, ctx):
                self.steps = []
                return super().reset(ctx)

            def decide(self, t, obs):
                x = self.feat(obs)[None, :]
                a = int(self.algo.predict(x)[0])
                self.steps.append((t, x[0], a))
                from controllers.rl import to_control
                return to_control(a, self.mu0, self.d)
        return Rec(_ALGO[arg], S0)
    if kind == "fixed":
        return make_controller({"kind": "fixed", "lam_mult": arg[0], "theta_mult": arg[1], "policy": arg[2]})
    if kind == "aimd":
        return make_controller({"kind": "aimd"})
    from two_phase import TwoPhase
    return TwoPhase(arg[0], arg[1], mu)


def job(args):
    name, scen, seed, S0 = args
    from controllers.rl import GRID
    kind, arg = CTRL[name]
    mu, sc, svc = mu0(), scenario(scen), service()
    inner = _controller(kind, arg, mu, S0)
    ton = escape_t_on(sc, svc, mu, seed)[0]
    r = Simulator(sc, svc, mu, Delayed(inner, ton), seed).run(bucket_s=1.0)
    att = attempt_table(r.log)
    d, T = sc.client.timeout, sc.T
    m = episode_metrics(r.log, T, mu, d, ton, t_from=ton, att=att)
    c = att[(att.t_complete >= ton) & (att.t_complete < T)]
    rr = c.r.to_numpy()
    q = lambda x, p: float(np.percentile(x, p)) if len(x) else float("nan")
    row = dict(controller=name, scenario=scen, seed=seed, t_on=ton, G_frac=m["G_frac"], d=d,
               n_completed=len(rr), p50_all=q(rr, 50), p99_all=q(rr, 99), p99_useful=q(rr[rr <= d], 99),
               share_late=float((rr > d).mean()) if len(rr) else float("nan"))
    steps = []
    if kind == "model":
        s1 = bin_series(att, T, d, 1.0)
        gp = s1.goodput.to_numpy(float) / mu
        k0 = int(round(ton))
        rew = gp[k0:int(T)]
        disc = GAMMA ** np.arange(len(rew))
        row.update(G_gamma=float((disc * rew).sum()), K=len(rew))
        p = LabelParams()
        s5 = bin_series(att, T, d, p.delta)
        meta = meta_series(s5, mu, p)
        grid = s5.t.to_numpy()
        algo = inner.algo
        st = inner.steps
        has_q = hasattr(algo, "predict_value") and "BC" not in type(algo).__name__
        if has_q and st:
            x0, a0 = st[0][1][None, :], np.array([st[0][2]])
            row["Q_hat"] = float(algo.predict_value(x0, a0)[0])
            xl, al = st[-1][1][None, :], np.array([st[-1][2]])
            row["G_gamma_tail"] = float((disc[:-1] * rew[:-1]).sum() + disc[-1] * algo.predict_value(xl, al)[0])
        for t, _, a in st:
            j = np.searchsorted(grid, t + 1e-9, "right") - 1
            l, th, pol = GRID[a]
            steps.append((name, scen, seed, t, t - ton, a, l, th, pol, int(meta[j]) if j >= 0 else 0))
    return row, steps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=None)
    ap.add_argument("--only", nargs="+", default=None)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--scenarios", nargs="+", default=ALL)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    S0 = json.loads(CALIB_FILE.read_text())["S0_service_median_s"]
    names = a.only or list(CTRL)
    jobs = [(n, s, test_seed(s, i), S0) for n in names for s in a.scenarios for i in range(a.seeds)]
    with Pool(a.procs) as pool:
        res = pool.map(job, jobs, chunksize=4)
    ep = pd.DataFrame([r for r, _ in res])
    st = pd.DataFrame([x for _, s in res for x in s],
                      columns=["controller", "scenario", "seed", "t", "t_rel", "action", "lam", "theta", "policy", "meta"])
    out = ROOT / "results/phaseD"; out.mkdir(exist_ok=True)
    ep.to_csv(out / f"muc48_detail_episodes{a.tag}.csv", index=False)
    if len(st):
        st.to_csv(out / f"muc48_detail_steps{a.tag}.csv.gz", index=False)
    # consistency with the published per-episode table
    ev = pd.read_csv(ROOT / "results/D/eval_test.csv")
    ev = ev[ev.protocol == "E"]
    key = {"B2": "B2", "B4": "B4", "TwoPhase": "TP_0.6x40",
           **{f"CQL_s{s}": f"cql_a0.5_s{s}" for s in range(3)}, **{f"B6_s{s}": f"b6_a0.5_s{s}" for s in range(3)},
           **{f"B7_s{s}": f"b7_s{s}" for s in range(3)}}
    chk = ep.assign(ref=ep.controller.map(key)).dropna(subset=["ref"]).merge(
        ev.rename(columns={"controller": "ref", "G_frac": "G_ref"})[["ref", "scenario", "seed", "G_ref"]],
        on=["ref", "scenario", "seed"], how="left")
    print(f"G_frac vs eval_test.csv: {len(chk)} episodes, max |diff| = {(chk.G_frac - chk.G_ref).abs().max():.2e}")


if __name__ == "__main__":
    main()
