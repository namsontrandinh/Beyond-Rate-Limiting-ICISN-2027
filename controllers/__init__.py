"""Controllers. Interface used by the simulator:
    interval: float                       control period Delta T (s)
    reset(ctx) -> Control                 called once at t = 0; ctx has mu0, d, K, scenario, seed
    decide(t, obs) -> Control             called every `interval`; obs = observation dict of the
                                          last interval (see Simulator._observation)
"""
from __future__ import annotations

import math

from sim.config import INF, Control

POLICIES = ("FIFO", "ORIG", "LIFO")
LAM_LEVELS = (0.3, 0.5, 0.7, 0.9, 1.1, INF)       # x mu0
THETA_LEVELS = (INF, 1.0, 0.5)                    # x d


def grid_controls():
    """The 54 fixed configurations of phase C / the RL action set: (lam_mult, theta_mult, p)."""
    return [(l, th, p) for l in LAM_LEVELS for th in THETA_LEVELS for p in POLICIES]


class Fixed:
    """Constant (lambda, theta, p). lam_mult in units of mu0, theta_mult in units of d.
    B0 = Fixed(INF, INF, 'FIFO'); B1 = Fixed(l*, INF, 'FIFO'); B3 = Fixed(l*, 1, 'ORIG')."""

    def __init__(self, lam_mult=INF, theta_mult=INF, policy="FIFO", interval=1.0):
        self.lam_mult, self.theta_mult, self.policy = lam_mult, theta_mult, policy
        self.interval = interval
        self.name = Control(lam_mult, theta_mult, policy).key().replace("lam=", "lam_x_mu0=") \
            .replace("theta=", "theta_x_d=")

    def reset(self, ctx):
        self.c = Control(self.lam_mult * ctx["mu0"], self.theta_mult * ctx["d"], self.policy)
        return self.c

    def decide(self, t, obs):
        return self.c


class AIMD:
    """B2: additive-increase / multiplicative-decrease on lambda only (theta = inf, FIFO).
    Signal: p95 latency of attempts completed in the last interval > d/2 -> lam *= beta;
    otherwise lam += alpha*mu0 per second. If nothing completed but work is queued, treat it
    as congested. [PROPOSED; parameters recorded in the run metadata]"""

    def __init__(self, alpha=0.05, beta=0.7, thresh_frac=0.5, lam0_mult=1.1, lam_min_mult=0.1,
                 lam_max_mult=1.5, interval=1.0):
        self.alpha, self.beta, self.thresh_frac = alpha, beta, thresh_frac
        self.lam0_mult, self.lam_min_mult, self.lam_max_mult = lam0_mult, lam_min_mult, lam_max_mult
        self.interval = interval
        self.name = f"AIMD(a={alpha},b={beta},thr={thresh_frac}d)"

    def reset(self, ctx):
        self.mu0, self.d = ctx["mu0"], ctx["d"]
        self.lam = self.lam0_mult * self.mu0
        return Control(self.lam, INF, "FIFO")

    def decide(self, t, obs):
        p95 = obs["lat_p95"]
        congested = (p95 > self.thresh_frac * self.d) if not math.isnan(p95) else obs["queue_len"] > 0
        if congested:
            self.lam *= self.beta
        else:
            self.lam += self.alpha * self.mu0 * self.interval
        self.lam = min(max(self.lam, self.lam_min_mult * self.mu0), self.lam_max_mult * self.mu0)
        return Control(self.lam, INF, "FIFO")


class AdaptiveLIFOCoDel:
    """Decision 57: adaptive LIFO + controlled delay (Maurer, "Fail at Scale", CACM 2015), no rate limit.
    Congested iff the queue has not been empty during the last N seconds. Congested: max queue age M, LIFO;
    normal: max queue age N, FIFO. M = M_mult*d, N = N_mult*d. Checked every `interval` (default 0.1 s,
    the period of the theta sweep) from `obs["q_last_empty"]` (exact: updated by the simulator at every queue
    change). Decides already at t_on under protocol E."""

    first_decision_at_switch = True

    def __init__(self, M_mult=0.25, N_mult=1.0, interval=0.1):
        self.M_mult, self.N_mult, self.interval = M_mult, N_mult, interval
        self.name = f"AdaptiveLIFOCoDel(M={M_mult}d,N={N_mult}d)"

    def reset(self, ctx):
        self.M, self.N = self.M_mult * ctx["d"], self.N_mult * ctx["d"]
        return Control(INF, self.N, "FIFO")

    def decide(self, t, obs):
        if t - obs["q_last_empty"] > self.N:
            return Control(INF, self.M, "LIFO")
        return Control(INF, self.N, "FIFO")


class Delayed:
    """Protocol E (escape, main protocol for RQ1 since 01/12): behave like B0 until t_on, then
    switch to `inner`. t_on comes from experiments/common.py:escape_t_on (first meta = 1 under B0)."""

    def __init__(self, inner, t_on, interval=1.0):
        self.inner, self.t_on, self.interval = inner, t_on, interval
        self.name = f"Delayed({getattr(inner, 'name', inner)},t_on={t_on})"

    def reset(self, ctx):
        self._c = self.inner.reset(ctx)
        return Control()

    def decide(self, t, obs):
        # Fix 04/12 (bug log D-1): a stateful inner controller (LearnedPolicy: EWMA features) must see every
        # observation from t = 0, as in the offline dataset, not only those after t_on. Inner controllers
        # with an `observe` method get the B0-phase observations; ones with `first_decision_at_switch`
        # decide already at t_on (same switch time as fixed configurations, whose reset control acts at t_on).
        obs_fn = getattr(self.inner, "observe", None)
        if t + 1e-9 < self.t_on:
            if obs_fn: obs_fn(t, obs)
            return Control()
        if t - self.t_on < self.interval - 1e-9:
            if getattr(self.inner, "first_decision_at_switch", False):
                return self.inner.decide(t, obs)
            if obs_fn: obs_fn(t, obs)
            return self._c
        return self.inner.decide(t, obs)
