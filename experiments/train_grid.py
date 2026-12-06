"""Run the whole phase-D training grid of docs/mdp.md section 5, resumable (skips finished models).

  CQL main : alpha in {0.5, 1, 2, 4} x training seeds {0, 1, 2} on d_main.npz
  B6       : the same grid on d_lam.npz (lambda-only actions)
  B7 (BC)  : training seeds {0, 1, 2} on d_main.npz
27 models, 200 000 gradient steps each. Meant for Colab (GPU) but runs anywhere.

  python experiments/train_grid.py --data-dir DIR --out-dir DIR [--device cuda:0] [--parallel 3] [--only cql|b6|b7]
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ALPHAS = [0.5, 1.0, 2.0, 4.0]
SEEDS = [0, 1, 2]
HERE = Path(__file__).resolve().parent


def jobs(data_dir: Path, out_dir: Path, only):
    J = []
    for grp, data in (("cql", "d_main.npz"), ("b6", "d_lam.npz")):
        for al in ALPHAS:
            for s in SEEDS:
                J.append((grp, ["--data", str(data_dir / data), "--algo", "cql", "--alpha", str(al),
                                "--seed", str(s)], out_dir / f"{grp}_a{al:g}_s{s}.d3"))
    for s in SEEDS:
        J.append(("b7", ["--data", str(data_dir / "d_main.npz"), "--algo", "bc", "--seed", str(s)],
                  out_dir / f"b7_s{s}.d3"))
    return [j for j in J if only is None or j[0] in only]


def done(out: Path) -> bool:
    """Finished = model file AND its .json marker (written last by train_cql.py) both exist."""
    return out.exists() and out.with_suffix(".json").exists()


def run(j, device, steps):
    grp, args, out = j
    if done(out):
        return f"skip {out.name} (already trained)"
    for stale in (out, out.with_suffix(".json"), out.with_name(out.stem + ".partial.d3"),
                  out.with_name(out.stem + ".partial.json")):
        stale.unlink(missing_ok=True)          # leftovers of an interrupted run
    cmd = [sys.executable, str(HERE / "train_cql.py"), *args, "--device", device, "--steps", str(steps),
           "--out", str(out)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    log = out.with_suffix(".log")
    log.write_text(r.stdout + r.stderr)
    return f"{'OK  ' if r.returncode == 0 else 'FAIL'} {out.name}: {r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr[-300:]}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--parallel", type=int, default=1)
    ap.add_argument("--steps", type=int, default=200000)
    ap.add_argument("--only", nargs="+", default=None)
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    J = jobs(Path(a.data_dir), out, a.only)
    print(f"{len(J)} models, {sum(not done(j[2]) for j in J)} to train", flush=True)
    with ThreadPoolExecutor(a.parallel) as ex:
        for msg in ex.map(lambda j: run(j, a.device, a.steps), J):
            print(msg, flush=True)


if __name__ == "__main__":
    main()
