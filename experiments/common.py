"""Shared helpers for experiments: building scenarios, running one episode, saving results."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from controllers import AIMD, Fixed  # noqa: E402
from metrics import LabelParams, episode_metrics  # noqa: E402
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


def run_episode(sc: Scenario, svc: ServiceConfig, mu: float, ctrl_spec: dict, seed: int,
                labels: LabelParams = LabelParams(), keep=False, bucket_s: float = 0.1):
    r = Simulator(sc, svc, mu, make_controller(ctrl_spec), seed).run(bucket_s=bucket_s)
    te = sc.trigger[1] if sc.trigger else None
    m = episode_metrics(r.log, sc.T, mu, sc.client.timeout, te, labels)
    return (m, r) if keep else m


def flat_scenario(rate_rps: float, T: float = 180.0, client: ClientConfig | None = None) -> Scenario:
    """Constant load in absolute RPS (use with mu0 = 1)."""
    return Scenario(name=f"flat{rate_rps:g}", T=T, segments=[[0.0, T, rate_rps]],
                    client=client or ClientConfig())
