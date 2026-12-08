"""Phase C sweep: 54 fixed configurations x scenarios x seeds -> tidy table.

  python experiments/sweep.py --seeds 20 --out results/sweep_fixed.csv
  python experiments/sweep.py --seeds 3 --scenarios S1 S6 --out results/sweep_quick.csv
  python experiments/sweep.py --protocol E --seeds 20 --out results/sweep_fixed_E.csv
  python experiments/sweep.py --protocol E --split val --seeds 10 --scenarios S1 S2 S3 S4 S6 S7 \
      --out results/phaseD/muc49_2_sweep_val_E.csv          # decision 49.2: fixed configs chosen on val seeds

--protocol P (prevention): controllers active from t = 0, metrics on [0, T).
--protocol E (escape, main for RQ1, decided 01/12): per (scenario, seed) B0 is run once to find
t_on = first meta(t) = 1 (capped at 120 s); every controller then runs B0 until t_on and is
evaluated on [t_on, T). Columns t_on and t_on_capped are added.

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

from common import ROOT, escape_t_on, mu0, run_episode, scenario, service
from controllers import grid_controls

ALL = ["S1", "S2", "S3", "S4", "S6", "S5", "S7"]   # S7 appended last so the seeds of S1-S6 stay unchanged


def config_name(spec):
    if spec["kind"] == "aimd":
        return "B2_AIMD"
    f = lambda x: "inf" if x == float("inf") else f"{x:g}"
    return f"lam{f(spec['lam_mult'])}_th{f(spec['theta_mult'])}_{spec['policy']}"


def t_on_job(args):
    scen, seed, mu, bucket = args
    t, capped = escape_t_on(scenario(scen), service(), mu, seed, bucket_s=bucket)
    return (scen, seed), (t, capped)


def job(args):
    scen, spec, seed, mu, bucket, ton = args
    sc, svc = scenario(scen), service()
    t0 = time.time()
    m, r = run_episode(sc, svc, mu, spec, seed, bucket_s=bucket, t_on=None if ton is None else ton[0], keep=True)
    if ton is not None:
        m.update(t_on=ton[0], t_on_capped=ton[1])
    # internal server state (decision 26): mean over [t_on + 10 s, T) (protocol E) or [trigger end + 10 s, T) (P)
    t_from = (ton[0] if ton is not None else (sc.trigger[1] if sc.trigger else 0.0)) + 10.0
    tr = r.trace[r.trace["t"] >= t_from]
    for col, key in (("running", "in_running"), ("U", "in_U"), ("h", "in_h"), ("queue_len", "in_queue"),
                     ("drop_rate", "in_drop_ps"), ("reject_rate", "in_reject_ps"), ("arr_total_rate", "in_load_ps")):
        m[key] = float(tr[col].mean()) if len(tr) else float("nan")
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
    ap.add_argument("--bucket", type=float, default=1.0, help="token bucket depth (s); 1.0 decided 01/12, 0.1 = ablation")
    ap.add_argument("--protocol", choices=["P", "E"], default="P")
    ap.add_argument("--split", choices=["test", "val"], default="test",
                    help="test = C2 seeds 1000*(i+1)+k (default); val = 300000+ (decision 49.2)")
    a = ap.parse_args()
    mu = mu0()
    specs = [{"kind": "fixed", "lam_mult": l, "theta_mult": th, "policy": p}
             for l, th, p in grid_controls()] + [{"kind": "aimd"}]
    out = Path(a.out)
    done = set()
    if out.exists():
        old = pd.read_csv(out)
        done = set(zip(old["config"], old["scenario"], old["seed"]))
    if a.split == "val":
        from common import val_seed
        pairs = [(scen, val_seed(scen, i)) for scen in ALL if scen in a.scenarios for i in range(a.seeds)]
    else:
        pairs = [(scen, 1000 * (si + 1) + i) for si, scen in enumerate(ALL) if scen in a.scenarios
                 for i in range(a.seeds)]
    tons = {}
    if a.protocol == "E":
        with Pool(a.procs) as pool:
            tons = dict(pool.map(t_on_job, [(sc_, sd, mu, a.bucket) for sc_, sd in pairs]))
        capped = sum(c for _, c in tons.values())
        print(f"protocol E: t_on found for {len(tons) - capped}/{len(tons)} (scenario, seed); "
              f"{capped} capped at 120 s")
    jobs = [(scen, spec, seed, mu, a.bucket, tons.get((scen, seed)))
            for scen, seed in pairs for spec in specs
            if (config_name(spec), scen, seed) not in done]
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
                                "protocol": a.protocol, "split": a.split,
                                "service": (ROOT / "scenarios/service.yaml").read_text()}, indent=1))


if __name__ == "__main__":
    main()
