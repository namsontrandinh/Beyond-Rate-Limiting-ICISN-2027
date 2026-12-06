"""Episode metrics from an event log. Used for BOTH the simulator and the JVM testbed.

Input log columns: attempt_id, request_id, attempt_index, t, type
  type in {arrive, admit, reject, drop, start, complete}

Definitions (handoff section 2):
  useful attempt     : complete with r = t_complete - t_arrive <= d
  lambda_orig(I)     : # attempts with k = 0 arriving in I / |I|
  gp(I)              : # useful attempts completing in I / |I|
  meta(t) = 1        : every sub-interval of length delta in [t - T_m, t) has
                         (i) lambda_orig <= eta * mu0  and  (ii) gp < kappa * lambda_orig
  G                  : # requests whose k = 0 attempt arrives in [0, T) and that have at least
                       one useful attempt, divided by T
  M                  : fraction of time in [0, T) with meta = 1
  recovery_time      : from trigger end until meta returns to 0 and stays 0 until T
                       (0 if meta never is 1 after the trigger end; inf if never recovers)

Discretisation choices (documented, not part of the paper definition):
  * "every sub-interval of length delta" is evaluated on the fixed grid of bins
    [i*delta, (i+1)*delta); meta is evaluated at grid points t = j*delta.
  * meta(t) = 0 for t < T_m (the window would reach before the episode start).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class LabelParams:
    kappa: float = 0.5
    eta: float = 1.0       # decided 02/12 (writing chat, item 10): was 0.9
    delta: float = 5.0     # decided 01/12 (writing chat): delta = 5 s, T_m = 10 s, eta = 0.9, kappa = 0.5
    T_m: float = 10.0


def load_log(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def attempt_table(log: pd.DataFrame) -> pd.DataFrame:
    """One row per attempt: request_id, k, t_arrive, t_complete, outcome, r."""
    aid = log["attempt_id"].to_numpy()
    if not np.issubdtype(aid.dtype, np.integer):
        aid, _ = pd.factorize(aid)
    n = int(aid.max()) + 1 if len(aid) else 0
    typ = log["type"].astype(str).to_numpy()
    t = log["t"].to_numpy(float)

    def col(name):
        out = np.full(n, np.nan)
        m = typ == name
        out[aid[m]] = t[m]
        return out

    req = np.full(n, -1, dtype=np.int64)
    req[aid] = log["request_id"].to_numpy()
    k = np.full(n, -1, dtype=np.int64)
    k[aid] = log["attempt_index"].to_numpy()
    tab = pd.DataFrame({"request_id": req, "k": k, "t_arrive": col("arrive"),
                        "t_reject": col("reject"), "t_drop": col("drop"),
                        "t_start": col("start"), "t_complete": col("complete")})
    tab = tab[~np.isnan(tab["t_arrive"].to_numpy())]
    tab["r"] = tab["t_complete"] - tab["t_arrive"]
    return tab


def bin_series(att: pd.DataFrame, T: float, d: float, delta: float = 1.0) -> pd.DataFrame:
    """Per-bin counts on [0, T) with bin width delta (rates = counts / delta)."""
    nb = int(round(T / delta))
    edges = np.arange(nb + 1) * delta

    def hist(x):
        x = x[~np.isnan(x)]
        return np.histogram(x, edges)[0]

    useful = att["r"].to_numpy() <= d
    ta, tc = att["t_arrive"].to_numpy(), att["t_complete"].to_numpy()
    s = pd.DataFrame({
        "t": edges[:-1],
        "arr_orig": hist(ta[att["k"].to_numpy() == 0]),
        "arr_total": hist(ta),
        "completions": hist(tc),
        "goodput": hist(tc[useful]),
        "wasted": hist(tc[~useful & ~np.isnan(tc)]),
        "rejects": hist(att["t_reject"].to_numpy()),
        "drops": hist(att["t_drop"].to_numpy()),
    })
    return s


def meta_series(s: pd.DataFrame, mu0: float, p: LabelParams) -> np.ndarray:
    """meta at grid points t_j = j*delta, j = 0..nbins-1 (uses bins j-w .. j-1)."""
    lam = s["arr_orig"].to_numpy(float) / p.delta
    gp = s["goodput"].to_numpy(float) / p.delta
    bad = (lam <= p.eta * mu0) & (gp < p.kappa * lam)
    w = int(round(p.T_m / p.delta))
    n = len(bad)
    meta = np.zeros(n, dtype=np.int8)
    if n <= w:
        return meta
    # number of bad bins in the w bins before j  (cumulative-sum trick)
    c = np.concatenate([[0], np.cumsum(bad)])
    j = np.arange(w, n)
    meta[w:] = (c[j] - c[j - w] == w)
    return meta


def _recovery(flags: np.ndarray, grid: np.ndarray, t_from: float, step: float) -> float:
    after = grid >= t_from - 1e-9
    if not after.any():
        return float("nan")
    f, g = flags[after], grid[after]
    if not f.any():
        return 0.0
    if f[-1]:
        return math.inf
    last = g[np.nonzero(f)[0][-1]]
    return float(last + step - t_from)


def first_meta_time(log: pd.DataFrame, T: float, mu0: float, d: float,
                    p: LabelParams = LabelParams(), t_min: float = 0.0) -> float:
    """First grid time t >= t_min with meta(t) = 1 (the label is known at t), or nan.
    Used by protocol E (escape): the evaluated controller is switched on at this time."""
    att = attempt_table(log)
    s = bin_series(att, T, d, p.delta)
    meta = meta_series(s, mu0, p)
    grid = s["t"].to_numpy()
    hit = np.nonzero((meta == 1) & (grid >= t_min - 1e-9))[0]
    return float(grid[hit[0]]) if len(hit) else float("nan")


def pre_trigger_check(log: pd.DataFrame, T: float, mu0: float, d: float, trig_start: float,
                      warmup: float = 20.0, p: LabelParams = LabelParams(),
                      min_gp_frac: float = 0.9) -> dict:
    """Decision 32 (03/12): a JVM run with a trigger is valid iff, on [warmup, trig_start),
    goodput >= min_gp_frac * original load and no grid point there has meta = 1.
    meta(t) uses bins before t, so grid points in (warmup, trig_start] are checked."""
    att = attempt_table(log)
    s1 = bin_series(att, T, d, 1.0)
    w = s1[(s1.t >= warmup) & (s1.t < trig_start)]
    gp_frac = float(w.goodput.sum() / max(w.arr_orig.sum(), 1))
    s = bin_series(att, T, d, p.delta)
    meta = meta_series(s, mu0, p)
    g = s["t"].to_numpy()
    n_meta = int(meta[(g > warmup + 1e-9) & (g <= trig_start + 1e-9)].sum())
    return dict(pre_gp_frac=gp_frac, pre_meta_points=n_meta,
                valid=bool(gp_frac >= min_gp_frac and n_meta == 0))


def service_median(log: pd.DataFrame, t0: float, t1: float, att: pd.DataFrame | None = None) -> float:
    """Median service time (complete - start) of attempts completed in [t0, t1); nan if none."""
    att = attempt_table(log) if att is None else att
    c = att[(att.t_complete >= t0) & (att.t_complete < t1)]
    return float((c.t_complete - c.t_start).median()) if len(c) else float("nan")


def capacity_C(log: pd.DataFrame, T: float, S0: float, window: float = 30.0,
               att: pd.DataFrame | None = None) -> float:
    """mdp.md section 7 / decision 35: C = median service time over the last `window` s / S0.
    C ~ 1: capacity recovered; C >> 1: the service is still slowed down (GC)."""
    return service_median(log, T - window, T, att) / S0


def episode_metrics(log: pd.DataFrame, T: float, mu0: float, d: float,
                    trigger_end: float | None, p: LabelParams = LabelParams(),
                    att: pd.DataFrame | None = None, t_from: float = 0.0) -> dict:
    """Episode metrics on the window [t_from, T).

    t_from = 0 (protocol P): whole episode, as before.
    t_from = t_on (protocol E, decided 01/12): only requests whose ORIGINAL attempt arrives in
    [t_on, T) count for G / G_frac; M, rates and wasted_ratio use the same window; G is per
    second of the window (T - t_on). Pass trigger_end = t_on so recovery is measured from t_on.
    """
    att = attempt_table(log) if att is None else att
    s = bin_series(att, T, d, p.delta)
    meta = meta_series(s, mu0, p)
    grid = s["t"].to_numpy()
    in_win = grid >= t_from - 1e-9

    ta = att["t_arrive"].to_numpy()
    a = att[(ta < T) & (ta >= t_from)]
    useful = (a["r"] <= d).to_numpy()
    # G: requests whose ORIGINAL attempt arrived in [0, T), with >= 1 useful attempt (any time)
    orig_reqs = a.loc[a["k"] == 0, "request_id"].unique()
    ok_reqs = att.loc[(att["r"] <= d).to_numpy(), "request_id"].unique()
    n_ok = np.isin(orig_reqs, ok_reqs).sum()
    n_done = int((~np.isnan(a["t_complete"].to_numpy())).sum())

    out = {
        "G": n_ok / (T - t_from),
        "G_frac": n_ok / max(len(orig_reqs), 1),
        "M": float(meta[in_win].mean()) if in_win.any() else float("nan"),
        "rejection_rate": float((~np.isnan(a["t_reject"].to_numpy())).sum()) / max(len(a), 1),
        "drop_rate": float((~np.isnan(a["t_drop"].to_numpy())).sum()) / max(len(a), 1),
        "wasted_ratio": float((~useful & ~np.isnan(a["t_complete"].to_numpy())).sum()) / max(n_done, 1),
        "retry_share": float((a["k"] > 0).mean()) if len(a) else 0.0,
        "n_orig": int(len(orig_reqs)),
        # independent sanity label (not in the paper definition): goodput over the last 60 s
        # of [0, T) is at least 90% of the original arrival rate there
        "healthy_at_end": bool(s.loc[s["t"] >= T - 60, "goodput"].sum()
                               >= 0.9 * s.loc[s["t"] >= T - 60, "arr_orig"].sum()),
    }
    if trigger_end is not None:
        rec = _recovery(meta.astype(bool), grid, trigger_end, p.delta)
        lam = s["arr_orig"].to_numpy(float) / p.delta
        gp = s["goodput"].to_numpy(float) / p.delta
        bad_bin = (lam <= p.eta * mu0) & (gp < p.kappa * lam)
        out.update(recovered=bool(not math.isinf(rec)), recovery_time=rec,
                   # secondary, per-bin (no T_m lag): see handoff discussion, point 1
                   recovery_time_bin=_recovery(bad_bin, grid, trigger_end, p.delta),
                   M_after_trigger=float(meta[grid >= trigger_end].mean()))
    return out


def sensitivity(log: pd.DataFrame, T: float, mu0: float, d: float, trigger_end: float | None,
                kappas=(0.3, 0.5, 0.7), etas=(0.8, 0.9, 1.0), T_ms=(5.0, 10.0, 20.0),
                delta: float = 1.0) -> pd.DataFrame:
    """Recompute labels for other (kappa, eta, T_m) without re-running anything."""
    att = attempt_table(log)
    rows = []
    for kp in kappas:
        for et in etas:
            for tm in T_ms:
                p = LabelParams(kp, et, delta, tm)
                m = episode_metrics(log, T, mu0, d, trigger_end, p, att=att)
                rows.append({"kappa": kp, "eta": et, "T_m": tm, **m})
    return pd.DataFrame(rows)
