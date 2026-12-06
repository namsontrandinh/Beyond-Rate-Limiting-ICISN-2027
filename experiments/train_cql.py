"""Phase D: train DiscreteCQL (main, B6) or DiscreteBC (B7) on a collected dataset, CPU only.
Settings fixed in docs/mdp.md section 5: MLP 2 x 256 ReLU, batch 256, Adam lr 3e-4, target update every
2000 steps, 200 000 gradient steps, gamma 0.99, alpha in {0.5, 1, 2, 4} x 3 training seeds, last model
(no checkpoint selection). Observations are standardised with the train-set mean/std, stored in the model.
Episode ends are timeouts (not terminals) in the dataset, so bootstrapping is not cut at T.

  python experiments/train_cql.py --data results/datasets/d_main.npz --algo cql --alpha 1 --seed 0 \
         --out results/models/cql_a1_s0.d3
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import d3rlpy
import numpy as np
import torch

from common import ROOT  # noqa: F401


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--algo", choices=["cql", "bc"], default="cql")
    ap.add_argument("--steps", type=int, default=200000)
    ap.add_argument("--alpha", type=float, default=1.0, help="CQL conservatism weight, grid {0.5,1,2,4}")
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--device", default="cpu", help="cpu or cuda:0 (Colab)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d3rlpy.seed(a.seed)
    z = np.load(a.data)
    ds = d3rlpy.dataset.MDPDataset(z["observations"], z["actions"].reshape(-1, 1), z["rewards"],
                                   z["terminals"], timeouts=z["timeouts"],
                                   action_space=d3rlpy.constants.ActionSpace.DISCRETE,
                                   action_size=54)
    assert z["terminals"].sum() == 0 and z["timeouts"].sum() > 0, "episode ends must be timeouts"
    torch.set_num_threads(a.threads)
    scaler = d3rlpy.preprocessing.StandardObservationScaler()
    enc = d3rlpy.models.encoders.VectorEncoderFactory(hidden_units=[256, 256], activation="relu")
    if a.algo == "cql":
        algo = d3rlpy.algos.DiscreteCQLConfig(learning_rate=a.lr, gamma=a.gamma, alpha=a.alpha,
                                              batch_size=256, target_update_interval=2000,
                                              encoder_factory=enc, observation_scaler=scaler).create(device=a.device)
    else:
        algo = d3rlpy.algos.DiscreteBCConfig(learning_rate=a.lr, batch_size=256,
                                             encoder_factory=enc, observation_scaler=scaler).create(device=a.device)
    t0 = time.time()
    algo.fit(ds, n_steps=a.steps, n_steps_per_epoch=min(a.steps, 5000), show_progress=False,
             save_interval=10**9, experiment_name=Path(a.out).stem, with_timestamp=False,
             logger_adapter=d3rlpy.logging.NoopAdapterFactory())
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    # crash-safe: write to a temporary name, then rename (atomic); the .json is written LAST and is the
    # marker that the model is complete (train_grid.py skips a model only if both files exist)
    out = Path(a.out)
    tmp = out.with_name(out.stem + ".partial.d3")
    algo.save(str(tmp))
    os.replace(tmp, out)
    jtmp = out.with_name(out.stem + ".partial.json")
    jtmp.write_text(json.dumps({**vars(a), "train_s": round(time.time() - t0, 1)}, indent=1))
    os.replace(jtmp, out.with_suffix(".json"))
    pred = algo.predict(z["observations"][:5000])
    print(f"saved {a.out} in {time.time() - t0:.0f}s; distinct actions predicted on data: {len(np.unique(pred))}; "
          f"agreement with behaviour on first 5000: {(pred == z['actions'][:5000]).mean():.2f}")


if __name__ == "__main__":
    main()
