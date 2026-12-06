"""Shared helpers for experiments: building scenarios, running one episode, saving results."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from controllers import AIMD, Delayed, Fixed  # noqa: E402
from metrics import LabelParams, episode_metrics, first_meta_time  # noqa: E402
from sim.config import (ClientConfig, Scenario, ServiceConfig, load_scenario,  # noqa: E402
                        load_service)
from sim.engine import Simulator  # noqa: E402

SCEN_DIR = ROOT / "scenarios"
SERVICE_FILE = SCEN_DIR / "service.yaml"
CALIB_FILE = ROOT / "results" / "calibration.json"


def service() -> ServiceConfig:
    return load_service(SERVICE_FILE)


def mu0() -> float:
    return json.loads(CALIB_FILE.read_text())["mu0"]


def scenario(name: str) -> Scenario:
    return load_scenario(SCEN_DIR / f"{name}.yaml")


def make_controller(spec: dict):
    spec = dict(spec)
    kind = spec.pop("kind")
    return {"fixed": Fixed, "aimd": AIMD}[kind](**spec)


# Seed sets (mdp.md section 4): three disjoint sets.
#   test       = the C2 sweep seeds, 1000 * (index in sweep.ALL + 1) + i, i < 20  (numbers in the paper)
#   train      = 200000 + 1000 * (index in TRAIN_ORDER) + i                      (data collection)
#   validation = 300000 + 1000 * (index in TRAIN_ORDER) + i                      (hyperparameter choice)
SEED_ORDER = ["S1", "S2", "S3", "S4", "S6", "S7", "S5"]


def train_seed(scen: str, i: int) -> int:
    return 200000 + 1000 * SEED_ORDER.index(scen) + i


def val_seed(scen: str, i: int) -> int:
    return 300000 + 1000 * SEED_ORDER.index(scen) + i


def test_seed(scen: str, i: int) -> int:
    from sweep import ALL                       # same convention as the C2 sweep
    return 1000 * (ALL.index(scen) + 1) + i


ESCAPE_CAP_S = 120.0   # protocol E: switch on at 120 s if B0 never got stuck (decision 01/12)


def escape_t_on(sc: Scenario, svc: ServiceConfig, mu: float, seed: int,
                labels: LabelParams = LabelParams(), bucket_s: float = 1.0) -> tuple[float, bool]:
    """Protocol E: run B0 (no control) and return (t_on, capped).
    t_on = first time meta(t) = 1 after the trigger starts; if never (or later than the cap),
    t_on = ESCAPE_CAP_S and capped = True. Until t_on every controller behaves exactly like B0
    (Delayed returns the no-op control and the RNG streams do not depend on the controller),
    so the trajectory up to t_on is identical for all controllers on the same seed."""
    r = Simulator(sc, svc, mu, Fixed(), seed).run(bucket_s=bucket_s)
    t_min = sc.trigger[0] if sc.trigger else 0.0
    t = first_meta_time(r.log, sc.T, mu, sc.client.timeout, labels, t_min=t_min)
    if math.isnan(t) or t > ESCAPE_CAP_S:
        return ESCAPE_CAP_S, True
    return t, False


def run_episode(sc: Scenario, svc: ServiceConfig, mu: float, ctrl_spec: dict, seed: int,
                labels: LabelParams = LabelParams(), keep=False, bucket_s: float = 1.0,
                t_on: float | None = None):
    """Protocol P (t_on None): controller active from t = 0, metrics on [0, T).
    Protocol E (t_on given): B0 until t_on, then the controller; metrics on [t_on, T)."""
    ctrl = make_controller(ctrl_spec)
    if t_on is not None:
        ctrl = Delayed(ctrl, t_on)
    r = Simulator(sc, svc, mu, ctrl, seed).run(bucket_s=bucket_s)
    if t_on is None:
        te = sc.trigger[1] if sc.trigger else None
        m = episode_metrics(r.log, sc.T, mu, sc.client.timeout, te, labels)
    else:
        m = episode_metrics(r.log, sc.T, mu, sc.client.timeout, t_on, labels, t_from=t_on)
    return (m, r) if keep else m


def flat_scenario(rate_rps: float, T: float = 180.0, client: ClientConfig | None = None) -> Scenario:
    """Constant load in absolute RPS (use with mu0 = 1)."""
    return Scenario(name=f"flat{rate_rps:g}", T=T, segments=[[0.0, T, rate_rps]],
                    client=client or ClientConfig())
