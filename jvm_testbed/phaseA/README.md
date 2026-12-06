# Phase A — Huang et al.'s original GC testbed on the PC

Source: `../original/` is an unmodified copy of `GC_Metastability/` from
https://github.com/lexiangh/Metastability (Huang et al., OSDI 2022), Apache-2.0, see `../original/LICENSE`.
Phase A only runs that code; nothing in `GCMetastability.java` is changed.

## 0. One-time setup (Ubuntu 24.04)

```bash
nproc; lscpu -e; free -h            # send this output back
sudo apt update && sudo apt install -y docker.io python3-pandas python3-matplotlib
sudo usermod -aG docker $USER       # then log out / log in
cd Beyond-Rate-Limiting-ICISN-2027/jvm_testbed/original && docker build -t exp . && cd ../phaseA
```

## 1. Smoke test (~3 min)

```bash
./run_one.sh 150 5000 120 256m runs/smoke && python3 summarize.py runs
```
Check `runs/smoke/timeline.png` and `runs/smoke/jvm_flags.txt` (which GC JDK 8 picked).

## 2. Load test → μ0 (~1 h)

```bash
./sweep.sh loadtest && python3 summarize.py runs
```
μ0 = highest RPS (trigger 0) where `end_goodput_ps ≈ end_arrivals_ps`, `end_queued ≈ 0`,
latency flat ~0.1–0.2 s. Narrow it with e.g. `./sweep.sh loadtest "260 270 280"`.

## 3. Grid RPS × trigger duration (~6 min per run)

Pick 6 RPS values around 0.5–0.95 μ0, start with heap 256m only (~3.5 h, run overnight):
```bash
HEAPS=256m ./sweep.sh grid "120 140 160 180 200 220" && python3 summarize.py runs --mu0 <MU0>
```

## 4. Three reference runs (600 s each)

```bash
./sweep.sh repeat <RPS> <TRIG_MS> 256m 3     # one clearly recovering, one stuck, one boundary point
```

## What "stuck" means here
`huang_success=False` **and** `end_queue_slope_ps >= 0` (backlog not draining) at the end.
`huang_success=False` with a clearly negative slope is a *slow drain*, not metastable; rerun it with `repeat` (600 s).

**Do not run anything else on the PC while experiments run.**

## Lab PC layout (decided 01/12/2026)
PC: 4 physical cores / 8 threads (CPU k and k+4 are HT siblings of core k).
Huang's m5.large = 2 vCPU = 1 physical core + HT sibling, so every run is pinned to `CPUSET=1,5` (default).
All runs are SEQUENTIAL, one at a time, nothing heavy running on the PC (decision 01/12: reliability over speed).
Order: ./preflight.sh -> build image -> ./preflight.sh image -> smoke test -> load test -> python3 loadtest_mu0.py runs (mu0 + optional refine) -> grid -> reference runs.
