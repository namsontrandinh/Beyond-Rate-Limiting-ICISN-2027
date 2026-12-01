"""Phase D: train DiscreteCQL (main) or DiscreteBC (B7) on a collected dataset, CPU only.

  python experiments/train_cql.py --data results/datasets/d_main.npz --algo cql --steps 50000 \
         --out results/models/cql_main.d3
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import d3rlpy
import numpy as np

from common import ROOT  # noqa: F401


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--algo", choices=["cql", "bc"], default="cql")
    ap.add_argument("--steps", type=int, default=50000)
    ap.add_argument("--alpha", type=float, default=1.0, help="CQL conservatism weight [PROPOSED]")
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d3rlpy.seed(a.seed)
    z = np.load(a.data)
    ds = d3rlpy.dataset.MDPDataset(z["observations"], z["actions"].reshape(-1, 1), z["rewards"],
                                   z["terminals"], timeouts=z["timeouts"],
                                   action_space=d3rlpy.constants.ActionSpace.DISCRETE,
                                   action_size=54)
    scaler = d3rlpy.preprocessing.StandardObservationScaler()
    if a.algo == "cql":
        algo = d3rlpy.algos.DiscreteCQLConfig(learning_rate=a.lr, gamma=a.gamma, alpha=a.alpha,
                                              batch_size=256, target_update_interval=2000,
                                              observation_scaler=scaler).create(device="cpu")
    else:
        algo = d3rlpy.algos.DiscreteBCConfig(learning_rate=a.lr, batch_size=256,
                                             observation_scaler=scaler).create(device="cpu")
    t0 = time.time()
    algo.fit(ds, n_steps=a.steps, n_steps_per_epoch=min(a.steps, 5000), show_progress=False,
             save_interval=10**9, experiment_name=Path(a.out).stem, with_timestamp=False,
             logger_adapter=d3rlpy.logging.NoopAdapterFactory())
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    algo.save(a.out)
    Path(a.out).with_suffix(".json").write_text(json.dumps({**vars(a), "train_s": round(time.time() - t0, 1)}, indent=1))
    pred = algo.predict(z["observations"][:5000])
    print(f"saved {a.out} in {time.time() - t0:.0f}s; distinct actions predicted on data: {len(np.unique(pred))}; "
          f"agreement with behaviour on first 5000: {(pred == z['actions'][:5000]).mean():.2f}")


if __name__ == "__main__":
    main()
