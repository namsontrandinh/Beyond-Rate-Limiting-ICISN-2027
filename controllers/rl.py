"""Phase D building blocks (provisional MDP from the paper draft; will follow mdp.md once it arrives).

  action  : index into the 54-config grid (controllers.grid_controls order)
  state   : Featurizer(obs) - only server-observable quantities (NO xi: U, U_f, h are excluded)
  reward  : R_n = gp([t_n, t_{n+1})) / mu0  (useful completions per second, normalised)

The SAME Featurizer runs offline (over a recorded trace) and online (inside LearnedPolicy), so
training and deployment see identical features.
"""
from __future__ import annotations

import math

import numpy as np

from sim.config import INF, Control

from . import LAM_LEVELS, POLICIES, THETA_LEVELS, grid_controls

GRID = grid_controls()
N_ACTIONS = len(GRID)
LAM_CAP = 2.0          # lambda = inf is encoded as 2.0 x mu0 in features
EWMA_ALPHA = 0.3       # [PROPOSED]

BASE_KEYS = ["arr_orig_rate", "arr_total_rate", "completions_rate", "goodput_rate",
             "queue_len", "oldest_age", "running", "lat_mean", "lat_p95", "drop_rate", "reject_rate"]


def action_index(lam_mult, theta_mult, policy) -> int:
    return GRID.index((lam_mult, theta_mult, policy))


def snap(c: Control, mu0: float, d: float) -> int:
    """Nearest grid action to an arbitrary control (used to discretise AIMD)."""
    lm = c.lam / mu0
    lam = min(LAM_LEVELS, key=lambda x: abs((LAM_CAP if math.isinf(x) else x) -
                                            (LAM_CAP if math.isinf(lm) else lm)))
    tm = c.theta / d
    th = min(THETA_LEVELS, key=lambda x: abs((3.0 if math.isinf(x) else x) - (3.0 if math.isinf(tm) else tm)))
    return action_index(lam, th, c.policy)


def to_control(a: int, mu0: float, d: float) -> Control:
    l, th, p = GRID[a]
    return Control(l * mu0, th * d, p)


def neighbours(a: int) -> list[int]:
    """Actions that differ from `a` in exactly one coordinate by one level (p: any other)."""
    l, th, p = GRID[a]
    li, ti = LAM_LEVELS.index(l), THETA_LEVELS.index(th)
    out = []
    for dl in (-1, 1):
        if 0 <= li + dl < len(LAM_LEVELS):
            out.append(action_index(LAM_LEVELS[li + dl], th, p))
    for dt in (-1, 1):
        if 0 <= ti + dt < len(THETA_LEVELS):
            out.append(action_index(l, THETA_LEVELS[ti + dt], p))
    out += [action_index(l, th, q) for q in POLICIES if q != p]
    return out


class Featurizer:
    """obs dict (Simulator._observation) -> feature vector. Stateful (EWMA)."""

    def __init__(self, mu0: float, d: float):
        self.mu0, self.d = mu0, d
        self.ewma = None

    def reset(self):
        self.ewma = None

    def raw(self, o: dict) -> np.ndarray:
        mu, d = self.mu0, self.d
        nan0 = lambda x: 0.0 if (x is None or (isinstance(x, float) and math.isnan(x))) else x
        return np.array([
            o["arr_orig_rate"] / mu, o["arr_total_rate"] / mu, o["completions_rate"] / mu,
            o["goodput_rate"] / mu, math.log1p(o["queue_len"]), min(o["oldest_age"] / d, 50.0),
            o["running"] / 100.0, min(nan0(o["lat_mean"]) / d, 50.0), min(nan0(o["lat_p95"]) / d, 50.0),
            o["drop_rate"] / mu, o["reject_rate"] / mu,
        ], dtype=np.float32)

    def __call__(self, o: dict) -> np.ndarray:
        x = self.raw(o)
        self.ewma = x.copy() if self.ewma is None else EWMA_ALPHA * x + (1 - EWMA_ALPHA) * self.ewma
        lm = o["lam"] / self.mu0
        tm = o["theta"] / self.d
        ctrl = np.array([LAM_CAP if math.isinf(lm) else lm, 3.0 if math.isinf(tm) else tm] +
                        [1.0 if o["policy"] == p else 0.0 for p in POLICIES], dtype=np.float32)
        return np.concatenate([x, self.ewma, ctrl])

    @property
    def dim(self):
        return 2 * len(BASE_KEYS) + 5


class GridBehavior:
    """Behaviour policy for data collection: an inner controller, snapped to the 54-action grid,
    with probability eps replaced by a random NEIGHBOUR of that action. Records the executed
    action index at every epoch (self.actions)."""

    def __init__(self, inner, eps: float, seed: int):
        self.inner, self.eps = inner, eps
        self.rng = np.random.default_rng(seed)
        self.interval = inner.interval
        self.name = f"Grid({getattr(inner, 'name', inner)},eps={eps})"

    def reset(self, ctx):
        self.mu0, self.d = ctx["mu0"], ctx["d"]
        self.actions = []
        a = snap(self.inner.reset(ctx), self.mu0, self.d)
        self.a0 = a
        return to_control(a, self.mu0, self.d)

    def decide(self, t, obs):
        a = snap(self.inner.decide(t, obs), self.mu0, self.d)
        if self.rng.random() < self.eps:
            a = int(self.rng.choice(neighbours(a)))
        self.actions.append(a)
        return to_control(a, self.mu0, self.d)


class LearnedPolicy:
    """Wraps a trained d3rlpy discrete algorithm as a simulator controller."""

    def __init__(self, algo, name="learned", interval=1.0, start_action=None):
        self.algo, self.name, self.interval = algo, name, interval
        self.start_action = start_action

    def reset(self, ctx):
        self.mu0, self.d = ctx["mu0"], ctx["d"]
        self.feat = Featurizer(self.mu0, self.d)
        a = self.start_action if self.start_action is not None else action_index(INF, INF, "FIFO")
        return to_control(a, self.mu0, self.d)

    def decide(self, t, obs):
        x = self.feat(obs)[None, :]
        a = int(self.algo.predict(x)[0])
        return to_control(a, self.mu0, self.d)
