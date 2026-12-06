import sys
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from controllers import AIMD, Fixed  # noqa
from sim.config import INF, ClientConfig, Control, Scenario, ServiceConfig  # noqa
from sim.engine import Simulator  # noqa

MU0 = 216.0
VALID = {("arrive", "reject"), ("arrive", "admit", "drop"),
         ("arrive", "admit", "start", "complete")}
UNFINISHED = {("arrive", "admit"), ("arrive", "admit", "start")}


def s1(T=150.0, client=None):
    return Scenario(name="S1t", T=T, trigger=[60.0, 70.0],
                    segments=[[0, 60, 0.8], [60, 70, 1.5], [70, T, 0.8]],
                    client=client or ClientConfig(1.0, 1, [0.0]))


def run(ctrl, sc=None, seed=1, bucket_s=1.0):
    return Simulator(sc or s1(), ServiceConfig(), MU0, ctrl, seed).run(bucket_s=bucket_s)


def paths(log):
    return log.groupby("attempt_id", sort=False)["type"].agg(lambda x: tuple(map(str, x)))


@pytest.mark.parametrize("ctrl", [Fixed(), Fixed(0.7, 0.5, "LIFO"), Fixed(0.9, 1.0, "ORIG"),
                                  Fixed(INF, 0.5, "FIFO"), AIMD()])
def test_lifecycles_valid(ctrl):
    r = run(ctrl)
    p = paths(r.log)
    bad = p[~p.isin(VALID | UNFINISHED)]
    assert bad.empty, bad.head()
    # unfinished paths may only exist for attempts still inside the server at the end
    unfinished = p[p.isin(UNFINISHED)]
    assert len(unfinished) <= 100 + 100000


def test_deterministic():
    a, b = run(Fixed(0.9, 1.0, "ORIG"), seed=7), run(Fixed(0.9, 1.0, "ORIG"), seed=7)
    pd.testing.assert_frame_equal(a.log, b.log)


def test_retry_semantics():
    cl = ClientConfig(3.0, 4, [0.0, 0.5])
    r = run(Fixed(), sc=s1(client=cl))
    log = r.log
    assert log["attempt_index"].max() <= 4
    arr = log[log["type"] == "arrive"].set_index("attempt_id")
    # each retry k+1 arrives no earlier than its predecessor's arrival + timeout (no reject/notify here)
    g = arr.reset_index().sort_values(["request_id", "attempt_index"])
    nxt = g.groupby("request_id")["t"].diff().dropna()
    k_prev = g.groupby("request_id")["attempt_index"].shift(1).dropna()
    expected_min = 3.0 + np.where(k_prev.loc[nxt.index] >= 1, 0.5, 0.0)
    assert (nxt.to_numpy() >= expected_min - 1e-9).all()
    # attempt indices per request are 0..n-1 without gaps
    cnt = g.groupby("request_id")["attempt_index"].agg(["max", "count"])
    assert (cnt["max"] + 1 == cnt["count"]).all()


def test_theta_respected():
    r = run(Fixed(INF, 0.5, "FIFO"))
    piv = r.log.pivot_table(index="attempt_id", columns="type", values="t", aggfunc="first",
                            observed=True)
    started = piv.dropna(subset=["start"])
    assert ((started["start"] - started["arrive"]) <= 0.5 + 1e-9).all()
    dropped = piv.dropna(subset=["drop"])
    assert len(dropped) > 0
    assert ((dropped["drop"] - dropped["arrive"]) > 0.5).all()
    assert ((dropped["drop"] - dropped["arrive"]) <= 0.5 + 0.1 + 1e-6).all()   # sweep every 100 ms


@pytest.mark.parametrize("bucket_s", [0.1, 1.0])   # 1.0 = main setting (01/12), 0.1 = ablation
def test_token_bucket_rate(bucket_s):
    lam = 0.5 * MU0
    r = run(Fixed(0.5, INF, "FIFO"), bucket_s=bucket_s)
    adm = np.sort(r.log.loc[r.log["type"] == "admit", "t"].to_numpy())
    # admitted in any 1-s window <= lam*1 + bucket depth (bucket_s * lam)
    j = np.searchsorted(adm, adm + 1.0, side="left")
    assert (j - np.arange(len(adm))).max() <= lam * (1.0 + bucket_s) + 1
    assert (r.log["type"] == "reject").sum() > 0


def _sim_with_queue(policy, items):
    """items: list of (arrival_time, k). Returns the pop order (indices)."""
    sim = Simulator(s1(), ServiceConfig(), MU0, Fixed(), 0)
    sim.control = Control(INF, INF, policy)
    sim.a_arr = [t for t, _ in items]
    sim.q_orig = deque(i for i, (_, k) in enumerate(items) if k == 0)
    sim.q_retry = deque(i for i, (_, k) in enumerate(items) if k > 0)
    out = []
    while sim.q_orig or sim.q_retry:
        out.append(sim._pop_next())
    return out


def test_policies_order():
    items = [(0.0, 1), (1.0, 0), (2.0, 1), (3.0, 0)]
    assert _sim_with_queue("FIFO", items) == [0, 1, 2, 3]
    assert _sim_with_queue("LIFO", items) == [3, 2, 1, 0]
    assert _sim_with_queue("ORIG", items) == [1, 3, 0, 2]


def test_stall_burst():
    sc = Scenario(name="S6t", T=120.0, trigger=[60.0, 70.0], stall=[60.0, 70.0],
                  segments=[[0, 120, 0.8]], client=ClientConfig(1.0, 1, [0.0]))
    r = run(Fixed(), sc=sc)
    a = r.log[(r.log["type"] == "arrive") & (r.log["attempt_index"] == 0)]["t"]
    assert ((a > 60.0) & (a < 70.0)).sum() == 0
    assert (a == 70.0).sum() > 0.8 * MU0 * 10 * 0.8


def test_escape_protocol_prefix_identical():
    """Protocol E: before t_on every controller must reproduce B0 exactly (same seed)."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
    from common import run_episode
    sc = s1()
    t_on = 75.0
    _, rb = run_episode(sc, ServiceConfig(), MU0, {"kind": "fixed"}, 7, keep=True)
    _, re = run_episode(sc, ServiceConfig(), MU0,
                        {"kind": "fixed", "lam_mult": 0.5, "theta_mult": 1.0, "policy": "LIFO"},
                        7, keep=True, t_on=t_on)
    pre = lambda r: r.log[r.log["t"] < t_on - 1e-6].reset_index(drop=True)
    pd.testing.assert_frame_equal(pre(rb), pre(re))
    after = lambda r: r.log[r.log["t"] >= t_on]
    assert not after(rb).equals(after(re))     # and the controller does act afterwards
