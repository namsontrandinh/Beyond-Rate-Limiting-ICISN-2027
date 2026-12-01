"""Measure mu0 by load test and check the model acceptance criteria (handoff 4.2).

mu0 := highest constant original-request rate (B0, scenario client d=1, K=1) such that, for
every seed, goodput over the last 2/3 of a 180 s run is >= 0.98 * rate and the backlog at the
end is small. Searched on a 1-RPS grid by bisection between lo and hi.

  python experiments/calibrate.py mu0            -> writes results/calibration.json
  python experiments/calibrate.py check          -> criteria (a) (b) (c) on S1 / smaller triggers
"""
from __future__ import annotations

import json
import sys
from multiprocessing import Pool

import numpy as np

from common import (CALIB_FILE, ROOT, Fixed, Simulator, flat_scenario, mu0, run_episode,
                    scenario, service)
from metrics import attempt_table, bin_series

SEEDS = (101, 102, 103)


def holds(args):
    rate, seed = args
    sc = flat_scenario(rate)
    r = Simulator(sc, service(), 1.0, Fixed(), seed).run()
    s = bin_series(attempt_table(r.log), sc.T, sc.client.timeout)
    tail = s[s["t"] >= sc.T / 3]
    ok = tail["goodput"].sum() >= 0.98 * tail["arr_orig"].sum()
    backlog = r.trace["queue_len"].iloc[-1]
    return bool(ok and backlog < 0.5 * rate)


def find_mu0(lo=50, hi=600, pool=None):
    def all_hold(rate):
        return all(pool.map(holds, [(rate, s) for s in SEEDS]))
    assert all_hold(lo), "lo does not hold"
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (mid, hi) if all_hold(mid) else (lo, mid)
        print(f"  bracket [{lo}, {hi}]")
    return lo


def check(pool):
    mu = mu0()
    print(f"mu0 = {mu}")
    svc = service()
    # (a) no trigger, 0.8 mu0, 300 s: stable
    sc = scenario("S1")
    sc.segments, sc.trigger, sc.name = [[0, sc.T, 0.8]], [], "S1_notrigger"
    res = pool.starmap(run_episode, [(sc, svc, mu, {"kind": "fixed"}, s) for s in range(10)])
    print("(a) no trigger 0.8mu0: G_frac", np.round([r["G_frac"] for r in res], 3),
          " M", [round(r["M"], 3) for r in res])
    # (b) S1 with B0: stuck
    sc = scenario("S1")
    res = pool.starmap(run_episode, [(sc, svc, mu, {"kind": "fixed"}, s) for s in range(10)])
    print("(b) S1 B0 recovered(meta):", [r["recovered"] for r in res],
          " healthy_at_end:", [r["healthy_at_end"] for r in res],
          " G_frac", np.round([r["G_frac"] for r in res], 3))
    # (c) smaller triggers recover: amplitude x duration table, fraction recovered of 5 seeds
    print("(c) fraction healthy_at_end [fraction recovered by meta], rows = trigger rate (x mu0), cols = duration (s)")
    durs = (1, 2, 5, 10)
    for amp in (1.1, 1.2, 1.3, 1.5):
        row = []
        for dur in durs:
            sc = scenario("S1")
            t0 = sc.trigger[0]
            sc.segments = [[0, t0, 0.8], [t0, t0 + dur, amp], [t0 + dur, sc.T, 0.8]]
            sc.trigger = [t0, t0 + dur]
            res = pool.starmap(run_episode, [(sc, svc, mu, {"kind": "fixed"}, s) for s in range(5)])
            row.append((np.mean([r["healthy_at_end"] for r in res]),
                        np.mean([r["recovered"] for r in res])))
        print(f"  {amp:4.1f} " + " ".join(f"{x:4.1f}[{y:3.1f}]" for x, y in row))


if __name__ == "__main__":
    with Pool() as pool:
        if sys.argv[1] == "mu0":
            mu = find_mu0(pool=pool)
            CALIB_FILE.parent.mkdir(exist_ok=True)
            CALIB_FILE.write_text(json.dumps({"mu0": mu, "seeds": SEEDS,
                                              "service": str(ROOT / "scenarios/service.yaml")}, indent=1))
            print("mu0 =", mu)
        else:
            check(pool)
