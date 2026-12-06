"""Merge offline datasets written by collect_data.py (npz + .episodes.csv), renumbering episodes.

  python experiments/merge_datasets.py OUT.npz IN1.npz IN2.npz ...
Rewrites OUT.coverage.csv and OUT.meta.json (sum of transitions, coverage and meta share).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from controllers import grid_controls
from controllers.rl import N_ACTIONS


def main():
    out, ins = Path(sys.argv[1]), [Path(p) for p in sys.argv[2:]]
    zs = [np.load(p) for p in ins]
    keys = zs[0].files
    merged, off = {k: [] for k in keys}, 0
    for z in zs:
        for k in keys:
            merged[k].append(z[k] + off if k == "episode" else z[k])
        off += int(z["episode"].max()) + 1
    merged = {k: np.concatenate(v) for k, v in merged.items()}
    np.savez_compressed(out, **merged)
    pd.concat([pd.read_csv(p.with_suffix(".episodes.csv")) for p in ins], ignore_index=True) \
        .to_csv(out.with_suffix(".episodes.csv"), index=False)
    cov = np.bincount(merged["actions"], minlength=N_ACTIONS)
    pd.DataFrame({"action": range(N_ACTIONS), "config": ["_".join(map(str, g)) for g in grid_controls()],
                  "count": cov}).to_csv(out.with_suffix(".coverage.csv"), index=False)
    metas = [json.loads(p.with_suffix(".meta.json").read_text()) for p in ins]
    m = dict(metas[0])
    m.update(parts=[{"file": p.name, **{k: mm[k] for k in ("seeds", "behaviours", "n_transitions")}}
                    for p, mm in zip(ins, metas)],
             n_transitions=int(len(merged["actions"])), meta_share=float(merged["meta_flag"].mean()))
    out.with_suffix(".meta.json").write_text(json.dumps(m, indent=1))
    lam_only = m.get("lam_only", False)
    from controllers.rl import LAM_ONLY
    allowed = LAM_ONLY if lam_only else list(range(N_ACTIONS))
    share = cov[allowed] / len(merged["actions"])
    print(f"{out.name}: episodes={off} transitions={len(merged['actions'])} min action share {share.min():.4f} "
          f"({'OK' if share.min() >= 0.005 else 'NOT MET'}), meta = 1 share {merged['meta_flag'].mean():.3f}")


if __name__ == "__main__":
    main()
