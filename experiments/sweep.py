"""Phase C sweep: 54 fixed configurations x scenarios x seeds -> tidy table.

  python experiments/sweep.py --seeds 20 --out results/sweep_fixed.csv
  python experiments/sweep.py --seeds 3 --scenarios S1 S6 --out results/sweep_quick.csv

Also runs B2 (AIMD) on the same scenarios/seeds. Seeds are 1000*scenario_index + i so every
(config, scenario, seed) triple sees the same arrival sample across configurations.
Resumable: rows already present in --out are skipped.
"""
from __future__ import annotations

import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

from common import ROOT, mu0, run_episode, scenario, service
from controllers import grid_controls

ALL = ["S1", "S2", "S3", "S4", "S6", "S5"]


def config_name(spec):
    if spec["kind"] == "aimd":
        return "B2_AIMD"
    f = lambda x: "inf" if x == float("inf") else f"{x:g}"
    return f"lam{f(spec['lam_mult'])}_th{f(spec['theta_mult'])}_{spec['policy']}"


def job(args):
    scen, spec, seed, mu, bucket = args
    sc, svc = scenario(scen), service()
    t0 = time.time()
    m = run_episode(sc, svc, mu, spec, seed, bucket_s=bucket)
    row = {"config": config_name(spec), "scenario": scen, "seed": seed, **m,
           "lam_mult": spec.get("lam_mult"), "theta_mult": spec.get("theta_mult"),
           "policy": spec.get("policy"), "wall_s": round(time.time() - t0, 3)}
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--scenarios", nargs="+", default=ALL)
    ap.add_argument("--out", default=str(ROOT / "results" / "sweep_fixed.csv"))
    ap.add_argument("--procs", type=int, default=None)
    ap.add_argument("--bucket", type=float, default=0.1, help="token bucket depth (s) [PROPOSED]")
    a = ap.parse_args()
    mu = mu0()
    specs = [{"kind": "fixed", "lam_mult": l, "theta_mult": th, "policy": p}
             for l, th, p in grid_controls()] + [{"kind": "aimd"}]
    out = Path(a.out)
    done = set()
    if out.exists():
        old = pd.read_csv(out)
        done = set(zip(old["config"], old["scenario"], old["seed"]))
    jobs = []
    for si, scen in enumerate(ALL):
        if scen not in a.scenarios:
            continue
        for i in range(a.seeds):
            seed = 1000 * (si + 1) + i
            for spec in specs:
                if (config_name(spec), scen, seed) not in done:
                    jobs.append((scen, spec, seed, mu, a.bucket))
    print(f"{len(jobs)} episodes to run (mu0={mu})")
    out.parent.mkdir(exist_ok=True, parents=True)
    t0 = time.time()
    buf = []
    with Pool(a.procs) as pool:
        for n, row in enumerate(pool.imap_unordered(job, jobs, chunksize=4), 1):
            buf.append(row)
            if len(buf) >= 200 or n == len(jobs):
                pd.DataFrame(buf).to_csv(out, mode="a", header=not out.exists(), index=False)
                buf = []
                print(f"  {n}/{len(jobs)}  {time.time() - t0:.0f}s", flush=True)
    meta = out.with_suffix(".meta.json")
    meta.write_text(json.dumps({"mu0": mu, "seeds": a.seeds, "bucket_s": a.bucket, "scenarios": a.scenarios,
                                "service": (ROOT / "scenarios/service.yaml").read_text()}, indent=1))


if __name__ == "__main__":
    main()
