"""mdp.md section 1: the 52-dim observation."""
import numpy as np

from controllers import Fixed
from controllers.rl import Featurizer, GridBehavior
from sim.config import Scenario
from sim.engine import Simulator
from experiments.common import scenario, service


def _trace(seed=1):
    sc = scenario("S1")
    sc = Scenario(name="s1short", T=120.0, segments=[[0, 60, 0.7], [60, 70, 1.5], [70, 120, 0.7]],
                  client=sc.client)
    ctrl = GridBehavior(Fixed(), eps=0.2, seed=seed, eps_uniform=0.2)
    r = Simulator(sc, service(), 270.0, ctrl, seed).run(bucket_s=1.0)
    return r.trace, sc


def test_shape_and_finite():
    tr, sc = _trace()
    f = Featurizer(270.0, sc.client.timeout, 0.106)
    X = np.stack([f(o) for o in tr.to_dict("records")])
    assert X.shape[1] == 52 == f.dim == len(Featurizer.names())
    assert np.isfinite(X).all()
    oh = X[:, 39:51]
    assert (oh[:, :6].sum(1) == 1).all() and (oh[:, 6:9].sum(1) == 1).all() and (oh[:, 9:12].sum(1) == 1).all()


def test_no_xi_and_reset():
    tr, sc = _trace()
    rec = tr.to_dict("records")
    f = Featurizer(270.0, sc.client.timeout, 0.106)
    a = np.stack([f(o) for o in rec])
    rec2 = [{k: v for k, v in o.items() if k not in ("U", "U_f", "h")} for o in rec]   # xi not needed
    f.reset()
    b = np.stack([f(o) for o in rec2])
    assert np.array_equal(a, b)
