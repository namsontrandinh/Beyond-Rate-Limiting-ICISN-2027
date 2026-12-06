import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from controllers import AIMD, Fixed, grid_controls  # noqa
from controllers.rl import (GRID, GridBehavior, N_ACTIONS, action_index, neighbours, snap,  # noqa
                            to_control)
from sim.config import INF, ClientConfig, Control, Scenario, ServiceConfig  # noqa
from sim.engine import Simulator  # noqa


def test_grid_roundtrip_and_neighbours():
    assert N_ACTIONS == 54
    for a in range(N_ACTIONS):
        c = to_control(a, 200.0, 1.0)
        assert snap(c, 200.0, 1.0) == a
        nb = neighbours(a)
        assert a not in nb and len(set(nb)) == len(nb)
        for b in nb:   # exactly one coordinate differs
            assert sum(x != y for x, y in zip(GRID[a], GRID[b])) == 1


def test_snap_aimd_value():
    a = snap(Control(0.83 * 200, INF, "FIFO"), 200.0, 1.0)
    assert GRID[a] == (0.9, INF, "FIFO")


def test_behaviour_records_executed_actions():
    sc = Scenario(name="t", T=60.0, trigger=[20.0, 25.0],
                  segments=[[0, 20, 0.8], [20, 25, 1.5], [25, 60, 0.8]], client=ClientConfig())
    beh = GridBehavior(AIMD(), eps=0.2, seed=3)
    r = Simulator(sc, ServiceConfig(), 216.0, beh, 1).run()
    tr = r.trace
    assert len(beh.actions) == len(tr)
    for a, (_, row) in zip(beh.actions, tr.iterrows()):
        c = to_control(a, 216.0, 1.0)
        assert math.isclose(row["next_lam"], c.lam) or (math.isinf(row["next_lam"]) and math.isinf(c.lam))
        assert row["next_policy"] == c.policy
