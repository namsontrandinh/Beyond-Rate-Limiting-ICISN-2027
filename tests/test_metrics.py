import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from metrics import LabelParams, attempt_table, bin_series, episode_metrics, meta_series  # noqa
from metrics.core import _recovery  # noqa


def mk(rows):
    return pd.DataFrame(rows, columns=["attempt_id", "request_id", "attempt_index", "t", "type"])


def test_attempt_outcomes_and_G():
    d, T = 1.0, 10.0
    log = mk([
        # req 0: useful on first attempt
        (0, 0, 0, 0.5, "arrive"), (0, 0, 0, 0.5, "admit"), (0, 0, 0, 0.6, "start"), (0, 0, 0, 0.9, "complete"),
        # req 1: attempt 0 too slow (wasted), retry 1 useful
        (1, 1, 0, 1.0, "arrive"), (1, 1, 0, 1.0, "admit"), (1, 1, 0, 1.1, "start"), (1, 1, 0, 2.5, "complete"),
        (2, 1, 1, 2.0, "arrive"), (2, 1, 1, 2.0, "admit"), (2, 1, 1, 2.0, "start"), (2, 1, 1, 2.2, "complete"),
        # req 2: rejected, retry dropped
        (3, 2, 0, 3.0, "arrive"), (3, 2, 0, 3.0, "reject"),
        (4, 2, 1, 3.0, "arrive"), (4, 2, 1, 3.0, "admit"), (4, 2, 1, 4.5, "drop"),
        # req 3: original arrives AFTER T -> not counted in G even though useful
        (5, 3, 0, 10.5, "arrive"), (5, 3, 0, 10.5, "admit"), (5, 3, 0, 10.5, "start"), (5, 3, 0, 10.7, "complete"),
        # req 4: original in [0,T), useful retry only after T -> counted
        (6, 4, 0, 9.5, "arrive"), (6, 4, 0, 9.5, "reject"),
        (7, 4, 1, 10.2, "arrive"), (7, 4, 1, 10.2, "admit"), (7, 4, 1, 10.2, "start"), (7, 4, 1, 10.4, "complete"),
    ])
    att = attempt_table(log)
    assert len(att) == 8
    m = episode_metrics(log, T, mu0=10.0, d=d, trigger_end=None)
    assert m["n_orig"] == 4                       # reqs 0,1,2,4
    assert math.isclose(m["G"], 3 / T)            # reqs 0,1,4
    assert math.isclose(m["rejection_rate"], 2 / 6)   # attempts arriving in [0,T): 0,1,2,3,4,6
    assert math.isclose(m["drop_rate"], 1 / 6)
    assert math.isclose(m["wasted_ratio"], 1 / 3)     # completions of attempts 0,1,2 -> 1 wasted


def test_bin_series_counts():
    log = mk([(0, 0, 0, 0.2, "arrive"), (0, 0, 0, 0.2, "admit"), (0, 0, 0, 0.2, "start"),
              (0, 0, 0, 1.5, "complete"),          # r = 1.3 > d -> wasted in bin 1
              (1, 0, 1, 1.2, "arrive"), (1, 0, 1, 1.2, "admit"), (1, 0, 1, 1.2, "start"),
              (1, 0, 1, 1.4, "complete")])
    s = bin_series(attempt_table(log), T=3.0, d=1.0)
    assert s["arr_orig"].tolist() == [1, 0, 0]
    assert s["arr_total"].tolist() == [1, 1, 0]
    assert s["goodput"].tolist() == [0, 1, 0]
    assert s["wasted"].tolist() == [0, 1, 0]


def test_meta_requires_all_bins():
    p = LabelParams(kappa=0.5, eta=0.9, delta=1.0, T_m=3.0)
    n = 10
    s = pd.DataFrame({"t": np.arange(n), "arr_orig": [8] * n, "goodput": [8] * n})
    s.loc[2:6, "goodput"] = 1         # bins 2..6 degraded
    s.loc[4, "arr_orig"] = 20         # bin 4 has a trigger-level load (> eta*mu0 = 9)
    s.loc[4, "goodput"] = 1
    meta = meta_series(s, mu0=10.0, p=p)
    # meta(t) uses bins t-3..t-1: t=5 -> 2,3,4 (4 bad by (i)) -> 0 ; t=7 -> 4,5,6 -> 0 ;
    # only windows fully in {2,3} or {5,6}: none of length 3 -> all 0
    assert meta.tolist() == [0] * n
    s.loc[4, "arr_orig"] = 8
    meta = meta_series(s, mu0=10.0, p=p)
    assert meta.tolist() == [0, 0, 0, 0, 0, 1, 1, 1, 0, 0]


def test_recovery():
    g = np.arange(10.0)
    assert _recovery(np.zeros(10, bool), g, 3.0, 1.0) == 0.0
    f = np.zeros(10, bool); f[4:7] = True
    assert _recovery(f, g, 3.0, 1.0) == 4.0           # last meta=1 at t=6 -> back at 7
    f[9] = True
    assert math.isinf(_recovery(f, g, 3.0, 1.0))
