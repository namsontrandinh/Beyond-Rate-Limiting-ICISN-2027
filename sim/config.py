"""Configuration objects for the simulator.

Everything a run depends on lives in these dataclasses, so a run is fully described by
(ServiceConfig, ClientConfig, Scenario, controller spec, seed) and can be saved as YAML/JSON.
Rates are in attempts per second, times in seconds.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml

INF = math.inf


@dataclass
class ServiceConfig:
    """Server model, shaped after Huang et al.'s GC testbed. [PROPOSED - calibrate on phase A]

    A task: holds one of m threads; first does `cpu_work` core-seconds of CPU (allocating
    its memory), then sleeps `sleep_s` while still holding the memory, then completes.
    CPU: `cores` cores shared equally (processor sharing) among tasks in their CPU phase,
    each task using at most one core.
    GC: every unit of CPU work costs an extra h(U_f) units (GC work is proportional to
    allocation, and each collection gets more expensive as the live set grows):
        h(U) = gc_base + gc_beta * U / (1 - U)
    U   = live memory / heap = (running * mem_task + queued * mem_queued) / heap
    U_f = U passed through an asymmetric low-pass filter (tau_up when rising, tau_down when
          falling): old-gen garbage accumulates and is cleared only by slow full GCs.
    """
    threads: int = 100
    cores: float = 2.0
    cpu_work: float = 0.004
    cpu_cv: float = 0.0       # coefficient of variation of cpu_work (gamma); 0 = deterministic
    sleep_s: float = 0.100
    heap_mb: float = 256.0
    mem_task_mb: float = 1.8
    mem_queued_mb: float = 0.0
    gc_base: float = 0.8
    gc_beta: float = 0.6
    u_cap: float = 0.97
    tau_up: float = 2.0
    tau_down: float = 10.0
    gc_tick: float = 0.05


@dataclass
class ClientConfig:
    """Client behaviour; the server cannot change any of this."""
    timeout: float = 1.0                 # d
    max_retries: int = 1                 # K (attempt_index 0..K)
    backoff: list = field(default_factory=lambda: [0.0])  # b_k, last value reused
    drop_notify: bool = False            # [PROPOSED] False: client learns a drop only at timeout

    def b(self, k: int) -> float:
        return self.backoff[min(k, len(self.backoff) - 1)] if self.backoff else 0.0

    @property
    def b_max(self) -> float:
        return max(self.backoff) if self.backoff else 0.0

    @property
    def tail(self) -> float:
        """Extra time after T so every request can finish its life cycle: (K+1)(d+b_max)."""
        return (self.max_retries + 1) * (self.timeout + self.b_max)


@dataclass
class Scenario:
    """Load profile in units of mu0, plus trigger description.

    segments: list of [t_start, t_end, rate_in_mu0] for ORIGINAL requests, covering [0, T).
    stall:    optional [t_start, t_end]: client withholds sending during the window and sends
              all withheld requests at t_end (Huang's 'capacity degradation' trigger, S6).
              Arrival time at the server is the time the request is actually sent.
    """
    name: str
    T: float = 300.0
    segments: list = field(default_factory=list)
    trigger: list = field(default_factory=list)       # [t_start, t_end] of the trigger
    stall: list | None = None
    client: ClientConfig = field(default_factory=ClientConfig)
    service_overrides: dict = field(default_factory=dict)   # e.g. {sleep_s: 0.14} for S3
    split: str = "train"                                     # train | test

    def service(self, base: ServiceConfig) -> ServiceConfig:
        d = asdict(base)
        d.update(self.service_overrides)
        return ServiceConfig(**d)


@dataclass
class Control:
    lam: float = INF          # admitted attempts per second (token bucket)
    theta: float = INF        # max queue age before drop
    policy: str = "FIFO"      # FIFO | ORIG | LIFO

    def key(self) -> str:
        f = lambda x: "inf" if math.isinf(x) else f"{x:g}"
        return f"lam={f(self.lam)}|theta={f(self.theta)}|p={self.policy}"


def load_scenario(path: str | Path) -> Scenario:
    raw = yaml.safe_load(Path(path).read_text())
    raw["client"] = ClientConfig(**raw.get("client", {}))
    return Scenario(**raw)


def load_service(path: str | Path) -> ServiceConfig:
    return ServiceConfig(**yaml.safe_load(Path(path).read_text()))


def to_dict(obj) -> dict:
    return asdict(obj)
