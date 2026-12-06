"""Discrete-event simulator: clients with timeout/retry -> admission (lambda) -> queue
(theta, policy) -> m threads -> CPU processor sharing with GC overhead (xi model).

Log schema (one row per event): attempt_id, request_id, attempt_index, t, type
type in {arrive, admit, reject, drop, start, complete}.
Each attempt follows exactly one of: arrive->reject | arrive->admit->drop |
arrive->admit->start->complete  (an attempt still in the server when the run stops has an
unfinished path; metrics treat it as not useful).
"""
from __future__ import annotations

import heapq
import math
from collections import deque
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import INF, Control, Scenario, ServiceConfig

# event kinds (ints are faster than strings in the heap)
EV_ARRIVE, EV_TIMEOUT, EV_CPU, EV_SLEEP_DONE, EV_GC_TICK, EV_SWEEP, EV_CONTROL, EV_END = range(8)

TYPE_NAMES = ["arrive", "admit", "reject", "drop", "start", "complete"]
T_ARRIVE, T_ADMIT, T_REJECT, T_DROP, T_START, T_COMPLETE = range(6)

# attempt server states
S_QUEUED, S_CPU, S_SLEEP, S_DONE, S_DROPPED, S_REJECTED = range(6)


@dataclass
class RunResult:
    log: pd.DataFrame          # event log, schema above
    trace: pd.DataFrame        # per control tick: internal state (U, U_f, h, queue, ...) + control
    meta: dict                 # T, mu0, d, K, trigger, seed, ...


def original_arrivals(sc: Scenario, mu0: float, rng: np.random.Generator) -> np.ndarray:
    """Sorted send times of original requests (k = 0) in [0, T), piecewise Poisson."""
    out = []
    for a, b, r in sc.segments:
        lam = r * mu0
        n = rng.poisson(lam * (b - a))
        out.append(np.sort(rng.uniform(a, b, n)))
    t = np.sort(np.concatenate(out)) if out else np.zeros(0)
    if sc.stall:
        s0, s1 = sc.stall
        t = np.where((t >= s0) & (t < s1), s1, t)   # withheld, then sent at once
        t = np.sort(t)
    return t


class Simulator:
    def __init__(self, scenario: Scenario, service: ServiceConfig, mu0: float, controller,
                 seed: int, record_log: bool = True):
        self.sc = scenario
        self.cfg = scenario.service(service)
        self.cl = scenario.client
        self.mu0 = mu0
        self.ctrl = controller
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.svc_rng = np.random.default_rng([seed, 1])   # separate stream: arrivals stay identical
        self.record_log = record_log

    # ------------------------------------------------------------------ helpers
    def _push(self, t, kind, payload=None):
        self._seq += 1
        heapq.heappush(self._heap, (t, self._seq, kind, payload))

    def _log(self, a, t, typ):
        if self.record_log:
            self._L_att.append(a)
            self._L_t.append(t)
            self._L_typ.append(typ)
        self._type_count[typ] += 1

    def _new_attempt(self, req, k):
        a = len(self.a_req)
        self.a_req.append(req)
        self.a_k.append(k)
        self.a_arr.append(0.0)
        self.a_start.append(0.0)
        self.a_state.append(-1)
        self.a_failed.append(False)
        return a

    # -------------------------------------------------- memory / GC / CPU sharing
    def _U(self):
        c = self.cfg
        live = (self.n_running * c.mem_task_mb + self.n_queued() * c.mem_queued_mb) / c.heap_mb
        return min(live, c.u_cap)

    def _h(self):
        u = min(self.U_f, self.cfg.u_cap)
        return self.cfg.gc_base + self.cfg.gc_beta * u / (1.0 - u)

    def _advance_cpu(self, t):
        if self.cpu_rate > 0:
            self.V += self.cpu_rate * (t - self.V_t)
        self.V_t = t

    def _reschedule_cpu(self, t):
        """Recompute the per-task CPU progress rate and the next CPU-phase completion."""
        n = len(self.cpu_heap)
        if n == 0:
            self.cpu_rate = 0.0
            return
        share = min(1.0, self.cfg.cores / n)
        self.cpu_rate = share / (1.0 + self._h())
        self.cpu_version += 1
        dt = max(0.0, (self.cpu_heap[0][0] - self.V) / self.cpu_rate)
        self._push(t + dt, EV_CPU, self.cpu_version)

    def _work(self):
        c = self.cfg
        if c.cpu_cv <= 0:
            return c.cpu_work
        k = 1.0 / (c.cpu_cv ** 2)                       # gamma shape; mean = cpu_work
        return float(self.svc_rng.gamma(k, c.cpu_work / k))

    # ------------------------------------------------------------- queue policy
    def n_queued(self):
        return len(self.q_orig) + len(self.q_retry)

    def _pop_next(self):
        qo, qr, p = self.q_orig, self.q_retry, self.control.policy
        if p == "ORIG":
            return qo.popleft() if qo else qr.popleft()
        if p == "FIFO":
            if qo and (not qr or self.a_arr[qo[0]] <= self.a_arr[qr[0]]):
                return qo.popleft()
            return qr.popleft()
        if p == "LIFO":
            if qo and (not qr or self.a_arr[qo[-1]] >= self.a_arr[qr[-1]]):
                return qo.pop()
            return qr.pop()
        raise ValueError(p)

    def _drop(self, a, t):
        self.a_state[a] = S_DROPPED
        self._log(a, t, T_DROP)
        self.w_drops += 1
        if self.cl.drop_notify:
            self._client_fail(a, t)

    def _dispatch(self, t):
        theta = self.control.theta
        started = False
        while self.n_running < self.cfg.threads and (self.q_orig or self.q_retry):
            a = self._pop_next()
            if t - self.a_arr[a] > theta:
                self._drop(a, t)
                continue
            if not started:
                self._advance_cpu(t)
                started = True
            self.a_state[a] = S_CPU
            self.a_start[a] = t
            self.n_running += 1
            self._log(a, t, T_START)
            heapq.heappush(self.cpu_heap, (self.V + self._work(), a))
        if started:
            self._reschedule_cpu(t)

    def _sweep(self, t):
        theta = self.control.theta
        if math.isinf(theta):
            return
        for q in (self.q_orig, self.q_retry):     # both deques are in arrival order
            while q and t - self.a_arr[q[0]] > theta:
                self._drop(q.popleft(), t)

    # ------------------------------------------------------------------- client
    def _send(self, req, k, t):
        a = self._new_attempt(req, k)
        self._push(t, EV_ARRIVE, a)

    def _client_fail(self, a, t):
        """Attempt a failed from the client's point of view (reject, notified drop, timeout)."""
        if self.a_failed[a]:
            return
        self.a_failed[a] = True
        req, k = self.a_req[a], self.a_k[a]
        if k < self.cl.max_retries and not self.req_ok[req]:
            self._send(req, k + 1, t + self.cl.b(k))

    # ------------------------------------------------------------------ events
    def _on_arrive(self, a, t):
        self.a_arr[a] = t
        self._log(a, t, T_ARRIVE)
        k = self.a_k[a]
        self.w_arr_total += 1
        if k == 0:
            self.w_arr_orig += 1
        # token bucket
        lam = self.control.lam
        if not math.isinf(lam):
            self.tokens = min(self.bucket_cap, self.tokens + lam * (t - self.tok_t))
            self.tok_t = t
            if self.tokens < 1.0:
                self.a_state[a] = S_REJECTED
                self._log(a, t, T_REJECT)
                self.w_rejects += 1
                self._client_fail(a, t)
                return
            self.tokens -= 1.0
        self._log(a, t, T_ADMIT)
        self.a_state[a] = S_QUEUED
        (self.q_orig if k == 0 else self.q_retry).append(a)
        self._push(t + self.cl.timeout, EV_TIMEOUT, a)
        self._dispatch(t)

    def _on_cpu(self, version, t):
        if version != self.cpu_version:
            return
        self._advance_cpu(t)
        eps = 1e-12
        while self.cpu_heap and self.cpu_heap[0][0] <= self.V + eps:
            _, a = heapq.heappop(self.cpu_heap)
            self.a_state[a] = S_SLEEP
            self._push(t + self.cfg.sleep_s, EV_SLEEP_DONE, a)
        self._reschedule_cpu(t)

    def _on_sleep_done(self, a, t):
        self.a_state[a] = S_DONE
        self.n_running -= 1
        self._log(a, t, T_COMPLETE)
        r = t - self.a_arr[a]
        self.w_lat.append(r)
        self.w_svc.append(t - self.a_start[a])
        if r <= self.cl.timeout:
            self.req_ok[self.a_req[a]] = True
            self.w_good += 1
        self.w_done += 1
        self._dispatch(t)

    def _on_timeout(self, a, t):
        # fires at arrive + d; an attempt already complete by now was useful (r <= d)
        if self.a_state[a] == S_DONE:
            return
        self._client_fail(a, t)

    def _on_gc_tick(self, t):
        U = self._U()
        tau = self.cfg.tau_up if U > self.U_f else self.cfg.tau_down
        dt = self.cfg.gc_tick
        self.U_f += (U - self.U_f) * (1.0 - math.exp(-dt / tau))
        self.U_now = U
        self._advance_cpu(t)
        self._reschedule_cpu(t)
        if t + dt < self.t_end:
            self._push(t + dt, EV_GC_TICK)

    def _observation(self, t):
        lat = np.asarray(self.w_lat) if self.w_lat else None
        oldest = min([self.a_arr[q[0]] for q in (self.q_orig, self.q_retry) if q], default=t)
        dt = self.ctrl.interval
        return {
            "t": t,
            "arr_orig_rate": self.w_arr_orig / dt,
            "arr_total_rate": self.w_arr_total / dt,
            "completions_rate": self.w_done / dt,
            "goodput_rate": self.w_good / dt,
            "queue_len": self.n_queued(),
            "oldest_age": t - oldest,
            "running": self.n_running,
            "lat_mean": float(lat.mean()) if lat is not None else float("nan"),
            "lat_p95": float(np.percentile(lat, 95)) if lat is not None else float("nan"),
            "lat_med": float(np.median(lat)) if lat is not None else float("nan"),
            "svc_med": float(np.median(self.w_svc)) if self.w_svc else float("nan"),
            "threads": self.cfg.threads,
            "drop_rate": self.w_drops / dt,
            "reject_rate": self.w_rejects / dt,
            "lam": self.control.lam, "theta": self.control.theta, "policy": self.control.policy,
            "mu0": self.mu0, "d": self.cl.timeout,
        }

    def _on_control(self, t):
        obs = self._observation(t)
        obs.update(U=self.U_now, U_f=self.U_f, h=self._h())
        new = self.ctrl.decide(t, obs)
        obs["next_lam"], obs["next_theta"], obs["next_policy"] = new.lam, new.theta, new.policy
        self.trace.append(obs)
        self._set_control(new, t)
        self.w_arr_orig = self.w_arr_total = self.w_done = self.w_good = 0
        self.w_drops = self.w_rejects = 0
        self.w_lat = []
        self.w_svc = []
        if t + self.ctrl.interval < self.t_end:
            self._push(t + self.ctrl.interval, EV_CONTROL)

    def _set_control(self, c: Control, t):
        old = getattr(self, "control", None)
        if old is not None and not math.isinf(old.lam):
            self.tokens = min(self.bucket_cap, self.tokens + old.lam * (t - self.tok_t))
        self.tok_t = t
        self.control = c
        if not math.isinf(c.lam):
            self.bucket_cap = max(1.0, c.lam * self.bucket_s)
            self.tokens = min(getattr(self, "tokens", self.bucket_cap), self.bucket_cap)
        if old is not None and (old.theta != c.theta or old.policy != c.policy):
            self._sweep(t)
            self._dispatch(t)

    # --------------------------------------------------------------------- run
    def run(self, bucket_s: float = 1.0) -> RunResult:
        sc, cl = self.sc, self.cl
        self.bucket_s = bucket_s                # token bucket depth in seconds [PROPOSED]
        self._heap, self._seq = [], 0
        self._L_att, self._L_t, self._L_typ = [], [], []
        self._type_count = [0] * 6
        self.a_req, self.a_k, self.a_arr, self.a_state, self.a_failed = [], [], [], [], []
        self.a_start = []
        self.q_orig, self.q_retry = deque(), deque()
        self.n_running = 0
        self.cpu_heap, self.V, self.V_t, self.cpu_rate, self.cpu_version = [], 0.0, 0.0, 0.0, 0
        self.U_f = self.U_now = 0.0
        self.trace = []
        self.w_arr_orig = self.w_arr_total = self.w_done = self.w_good = 0
        self.w_drops = self.w_rejects = 0
        self.w_lat = []
        self.w_svc = []
        self.t_end = sc.T + cl.tail
        self.tokens, self.tok_t = 0.0, 0.0
        self._set_control(self.ctrl.reset(self._context()), 0.0)
        self.tokens = self.bucket_cap if not math.isinf(self.control.lam) else 0.0

        orig = original_arrivals(sc, self.mu0, self.rng)
        self.req_ok = np.zeros(len(orig), dtype=bool)
        oi, n_orig = 0, len(orig)

        self._push(0.0, EV_GC_TICK)
        self._push(0.1, EV_SWEEP)
        self._push(self.ctrl.interval, EV_CONTROL)
        self._push(self.t_end, EV_END)
        heap = self._heap
        while True:
            if oi < n_orig and orig[oi] <= heap[0][0]:
                t = float(orig[oi])
                a = self._new_attempt(oi, 0)
                oi += 1
                self._on_arrive(a, t)
                continue
            t, _, kind, p = heapq.heappop(heap)
            if kind == EV_ARRIVE:
                self._on_arrive(p, t)
            elif kind == EV_SLEEP_DONE:
                self._on_sleep_done(p, t)
            elif kind == EV_CPU:
                self._on_cpu(p, t)
            elif kind == EV_TIMEOUT:
                self._on_timeout(p, t)
            elif kind == EV_GC_TICK:
                self._on_gc_tick(t)
            elif kind == EV_SWEEP:
                self._sweep(t)
                if t + 0.1 < self.t_end:
                    self._push(t + 0.1, EV_SWEEP)
            elif kind == EV_CONTROL:
                self._on_control(t)
            elif kind == EV_END:
                break
        return self._result()

    def _context(self):
        return {"mu0": self.mu0, "d": self.cl.timeout, "K": self.cl.max_retries,
                "scenario": self.sc.name, "seed": self.seed}

    def _result(self) -> RunResult:
        att = np.asarray(self._L_att, dtype=np.int64)
        req = np.asarray(self.a_req, dtype=np.int64)
        k = np.asarray(self.a_k, dtype=np.int16)
        log = pd.DataFrame({
            "attempt_id": att,
            "request_id": req[att] if len(att) else req[:0],
            "attempt_index": k[att] if len(att) else k[:0],
            "t": np.asarray(self._L_t, dtype=float),
            "type": pd.Categorical.from_codes(np.asarray(self._L_typ, dtype=np.int8),
                                               categories=TYPE_NAMES),
        })
        meta = {"T": self.sc.T, "mu0": self.mu0, "d": self.cl.timeout, "K": self.cl.max_retries,
                "trigger": list(self.sc.trigger), "seed": self.seed, "scenario": self.sc.name,
                "controller": getattr(self.ctrl, "name", type(self.ctrl).__name__),
                "t_end": self.t_end, "n_original": int(len(self.req_ok)),
                "event_counts": dict(zip(TYPE_NAMES, self._type_count))}
        return RunResult(log=log, trace=pd.DataFrame(self.trace), meta=meta)
