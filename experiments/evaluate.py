"""Phase D: evaluate trained policies in the simulator loop with the phase C metrics.

  python experiments/evaluate.py --model results/models/cql_main.d3 --name B_CQL --seeds 20 \
         --out results/eval_rl.csv
Seeds differ from training data seeds (training uses 200000+, phase C sweep 1000+).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import d3rlpy
import pandas as pd
import torch

from common import ROOT, mu0, scenario, service
from controllers.rl import LearnedPolicy
from metrics import episode_metrics
from sim.engine import Simulator

ALL = ["S1", "S2", "S3", "S4", "S6", "S5"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--scenarios", nargs="+", default=ALL)
    ap.add_argument("--bucket", type=float, default=0.1)
    ap.add_argument("--out", default=str(ROOT / "results" / "eval_rl.csv"))
    a = ap.parse_args()
    torch.set_num_threads(1)
    algo = d3rlpy.load_learnable(a.model, device="cpu")
    mu = mu0()
    rows = []
    for si, s in enumerate(a.scenarios):
        sc = scenario(s)
        for i in range(a.seeds):
            seed = 900000 + 1000 * si + i
            r = Simulator(sc, service(), mu, LearnedPolicy(algo, a.name), seed).run(bucket_s=a.bucket)
            m = episode_metrics(r.log, sc.T, mu, sc.client.timeout, sc.trigger[1])
            acts = r.trace[["next_lam", "next_theta", "next_policy"]].astype(str).agg("|".join, axis=1)
            rows.append({"config": a.name, "scenario": s, "seed": seed, **m,
                         "n_distinct_actions": acts.nunique()})
        d = pd.DataFrame([x for x in rows if x["scenario"] == s])
        print(f"{s}: G_frac {d['G_frac'].mean():.3f} ± {d['G_frac'].std():.3f}  "
              f"healthy {d['healthy_at_end'].mean():.2f}  M {d['M'].mean():.3f}")
    out = Path(a.out)
    pd.DataFrame(rows).to_csv(out, mode="a", header=not out.exists(), index=False)


if __name__ == "__main__":
    main()
