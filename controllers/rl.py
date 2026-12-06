"""Phase D building blocks, following docs/mdp.md (03/12/2026).

  action  : index into the 54-config grid (controllers.grid_controls order), Delta T = 1 s
  state   : Featurizer(obs) - 52 dims, only from the log L_{<= t_n} (NO xi: U, U_f, h are excluded)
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


class FeaturizerDraft:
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


RAW_NAMES = ["arr_orig", "arr_total", "retry_share", "reject", "drop", "completions", "goodput",
             "queue", "oldest_age", "running", "lat_med", "lat_p95", "svc_med"]
HALF_LIVES = (3.0, 15.0)     # EWMA half-lives in seconds (mdp.md 1.2)


class Featurizer:
    """mdp.md section 1: obs dict (Simulator._observation, window [t_{n-1}, t_n)) -> 52-dim vector.

      13 raw features (1.1)  +  EWMA half-life 3 s  +  EWMA half-life 15 s  (1.2)
      + one-hot of the control applied in the window just ended, u_{n-1}: lambda (6), theta (3), p (3)
      + flag 'no completion in the window' (1)                                    (1.3)
    Raw normalisation: rates / mu0, queue / mu0 (seconds of work), oldest age / d, running / m,
    latency median and p95 / d, service-time median / S0.
    Features 11-13 keep the previous value when the window has no completion (flag = 1); before the
    first completion they take their healthy values (lat_med = lat_p95 = S0 / d, svc_med = 1) - this
    start value is a choice of the code chat, mdp.md does not fix it.
    Stateful (EWMA, last 11-13): call reset() at the start of every episode. The same object is used
    offline (over a recorded trace) and online (LearnedPolicy), so training and deployment agree.
    Dataset-level standardisation (mean/std on the train set) is done by the training script."""

    def __init__(self, mu0: float, d: float, S0: float):
        self.mu0, self.d, self.S0 = mu0, d, S0
        self.alphas = np.array([1.0 - 2.0 ** (-1.0 / h) for h in HALF_LIVES], dtype=np.float64)
        self.reset()

    def reset(self):
        self.ew = None
        self.last = np.array([self.S0 / self.d, self.S0 / self.d, 1.0])

    def raw(self, o: dict) -> tuple[np.ndarray, float]:
        mu, d = self.mu0, self.d
        tot = o["arr_total_rate"]
        nan = lambda x: x is None or (isinstance(x, float) and math.isnan(x))
        no_done = o["completions_rate"] <= 0 or nan(o.get("svc_med"))
        if not no_done:
            self.last = np.array([o["lat_med"] / d, o["lat_p95"] / d, o["svc_med"] / self.S0])
        x = np.concatenate([[o["arr_orig_rate"] / mu, tot / mu,
                             (tot - o["arr_orig_rate"]) / tot if tot > 0 else 0.0,
                             o["reject_rate"] / mu, o["drop_rate"] / mu, o["completions_rate"] / mu,
                             o["goodput_rate"] / mu, o["queue_len"] / mu, o["oldest_age"] / d,
                             o["running"] / o["threads"]], self.last])
        return x, float(no_done)

    def onehot(self, o: dict) -> np.ndarray:
        a = snap(Control(o["lam"], o["theta"], o["policy"]), self.mu0, self.d)
        l, th, p = GRID[a]
        v = np.zeros(12)
        v[LAM_LEVELS.index(l)] = 1.0
        v[6 + THETA_LEVELS.index(th)] = 1.0
        v[9 + POLICIES.index(p)] = 1.0
        return v

    def __call__(self, o: dict) -> np.ndarray:
        x, flag = self.raw(o)
        if self.ew is None:
            self.ew = np.stack([x, x])
        else:
            self.ew = self.alphas[:, None] * x[None, :] + (1.0 - self.alphas[:, None]) * self.ew
        return np.concatenate([x, self.ew[0], self.ew[1], self.onehot(o), [flag]]).astype(np.float32)

    @property
    def dim(self):
        return 3 * len(RAW_NAMES) + 12 + 1

    @staticmethod
    def names():
        return (RAW_NAMES + [f"{n}_ew3" for n in RAW_NAMES] + [f"{n}_ew15" for n in RAW_NAMES]
                + [f"lam_{l}" for l in LAM_LEVELS] + [f"theta_{t}" for t in THETA_LEVELS]
                + [f"p_{p}" for p in POLICIES] + ["no_completion"])


LAM_ONLY = [a for a, (l, th, p) in enumerate(GRID) if math.isinf(th) and p == "FIFO"]   # 6 actions (B6)


class GridBehavior:
    """Behaviour policy for data collection: an inner controller, snapped to the 54-action grid, then
    noise (decided 01/12, item 6b):
      * with prob eps          -> a random NEIGHBOUR of that action
      * with prob eps_uniform  -> a uniformly random action (all 54, or the 6 lambda-only ones)
    lam_only=True restricts every action to theta = inf, FIFO (dataset for B6, item 6a).
    t_from: no noise before this time (protocol E: pure B0 until t_on so the system really gets stuck,
    item 6c). Records the executed action index at every epoch (self.actions)."""

    def __init__(self, inner, eps: float, seed: int, eps_uniform: float = 0.0,
                 lam_only: bool = False, t_from: float = 0.0):
        self.inner, self.eps, self.eps_u = inner, eps, eps_uniform
        self.lam_only, self.t_from = lam_only, t_from
        self.rng = np.random.default_rng(seed)
        self.interval = inner.interval
        self.name = f"Grid({getattr(inner, 'name', inner)},eps={eps},epsU={eps_uniform})"

    def _allowed(self, cands):
        return [c for c in cands if c in LAM_ONLY] if self.lam_only else cands

    def _project(self, a):          # lambda-only: keep lambda, force theta = inf, FIFO
        if not self.lam_only:
            return a
        l, _, _ = GRID[a]
        return action_index(l, INF, "FIFO")

    def reset(self, ctx):
        self.mu0, self.d = ctx["mu0"], ctx["d"]
        self.actions = []
        if hasattr(self.inner, "reset_rng"):
            self.inner.reset_rng(self.rng)
        a = self._project(snap(self.inner.reset(ctx), self.mu0, self.d))
        self.a0 = a
        return to_control(a, self.mu0, self.d)

    def decide(self, t, obs):
        a = self._project(snap(self.inner.decide(t, obs), self.mu0, self.d))
        if t >= self.t_from - 1e-9:
            u = self.rng.random()
            if u < self.eps_u:
                pool = LAM_ONLY if self.lam_only else list(range(N_ACTIONS))
                a = int(self.rng.choice(pool))
            elif u < self.eps_u + self.eps:
                nb = self._allowed(neighbours(a))
                if nb:
                    a = int(self.rng.choice(nb))
        self.actions.append(a)
        return to_control(a, self.mu0, self.d)


class RandomHold:
    """Behaviour 'random-hold' (item 6b): hold a uniformly random grid action for 10-20 s, then switch.
    Wrapped in GridBehavior like any other inner controller (its rng is set by GridBehavior.reset)."""

    def __init__(self, lam_only: bool = False, hold=(10.0, 20.0), seed: int = 0):
        self.lam_only, self.hold, self.interval = lam_only, hold, 1.0
        self.name = "RandomHold" + ("_lam" if lam_only else "")
        self.rng = np.random.default_rng(seed)

    def reset_rng(self, rng):
        self.rng = rng

    def _pick(self):
        pool = LAM_ONLY if self.lam_only else list(range(N_ACTIONS))
        self.a = int(self.rng.choice(pool))
        self.until = self.t + float(self.rng.uniform(*self.hold))

    def reset(self, ctx):
        self.mu0, self.d, self.t = ctx["mu0"], ctx["d"], 0.0
        self._pick()
        return to_control(self.a, self.mu0, self.d)

    def decide(self, t, obs):
        self.t = t
        if t >= self.until:
            self._pick()
        return to_control(self.a, self.mu0, self.d)


class LearnedPolicy:
    """Wraps a trained d3rlpy discrete algorithm as a simulator controller."""

    def __init__(self, algo, S0: float, name="learned", interval=1.0, start_action=None):
        self.algo, self.name, self.interval = algo, name, interval
        self.S0, self.start_action = S0, start_action

    def reset(self, ctx):
        self.mu0, self.d = ctx["mu0"], ctx["d"]
        self.feat = Featurizer(self.mu0, self.d, self.S0)
        a = self.start_action if self.start_action is not None else action_index(INF, INF, "FIFO")
        return to_control(a, self.mu0, self.d)

    first_decision_at_switch = True      # under protocol E: decide at t_on (see controllers.Delayed)

    def observe(self, t, obs):
        """Feed an observation without deciding (B0 phase of protocol E), so EWMA state matches the dataset."""
        self.feat(obs)

    def decide(self, t, obs):
        x = self.feat(obs)[None, :]
        a = int(self.algo.predict(x)[0])
        return to_control(a, self.mu0, self.d)
