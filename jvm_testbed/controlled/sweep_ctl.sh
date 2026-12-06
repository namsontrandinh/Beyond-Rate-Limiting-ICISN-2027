#!/usr/bin/env bash
# Phase E sweeps on the CONTROLLED testbed (heap 256m, the heap the simulator is calibrated on).
# Sequential, resumable (a run with events.csv is skipped). Results in ./runs/<name>/.
#
#   ./sweep_ctl.sh loadtest ["R1 R2 ..."]   # step E1: mu0 of THIS program (no trigger, no retries, 150 s)
#        then: python3 ctl_loadtest_mu0.py runs
#   MU0=<mu0_ctl> ./sweep_ctl.sh thetacheck # step E2: does theta + FIFO help ESCAPE? (protocol E, ctl_on)
#   MU0=262 BASE=0.70 TP_LAM=<x> TP_HOLD=<s> ./sweep_ctl.sh e3 [SEEDS]
#                                           # step E3 (decision 36): B0, lambda-only, theta=d+FIFO, B4, two-phase,
#                                           #   S1-like, protocol E (ctl_on=90), default seeds "1 2 3 4 5"
#   MU0=262 BASE=0.70 ./sweep_ctl.sh e4 [SEEDS]
#                                           # step E4 (decision 46): B0 and B4 under the S4 client (d=3 s, K=4,
#                                           #   b=0), ctl_on=120, default seeds "1 2 3 4 5"
# Base load of every scenario: BASE (default 0.75, decision pending on the 0.75 / 0.70 checks).
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
runs="$here/runs"; mkdir -p "$runs"
heap=${HEAP:-256m}
base_frac=${BASE:-0.75}
rps() { python3 -c "print(round($1 * ${MU0:?set MU0=<mu0 of the controlled program>}))"; }

case "${1:-}" in
  loadtest)
    # no trigger (trig_mult=1), no retries (K=0), long client timeout: pure capacity, like phase A
    for r in ${2:-160 180 200 220 240 250 260 270 280 300}; do
      "$here/run_ctl.sh" "$heap" "$runs/load_r${r}" base_rps="$r" T=150 trig_mult=1 K=0 d=30 seed=1
    done ;;
  thetacheck)
    # S1-like (base load BASE*mu0, spike 1.5*mu0 for 10 s at t=60, d=1 s, K=1), controls switched on at
    # ctl_on=90 s (system already stuck under B0). theta in seconds (d = 1 s); lambda in attempts/s.
    b=$(rps "$base_frac"); trig=$(python3 -c "print(1.5 / $base_frac)")
    common="base_rps=$b trig_mult=$trig d=1 K=1 T=300 ctl_on=90"
    lam=$(rps 0.6)
    for seed in 1 2 3; do
      "$here/run_ctl.sh" "$heap" "$runs/tc_B0_s$seed"            $common seed=$seed
      "$here/run_ctl.sh" "$heap" "$runs/tc_lam0.6_s$seed"        $common seed=$seed lambda="$lam"
      "$here/run_ctl.sh" "$heap" "$runs/tc_thd_FIFO_s$seed"      $common seed=$seed theta=1 policy=FIFO
      "$here/run_ctl.sh" "$heap" "$runs/tc_thd_LIFO_s$seed"      $common seed=$seed theta=1 policy=LIFO
      "$here/run_ctl.sh" "$heap" "$runs/tc_lam0.6_thd_ORIG_s$seed" $common seed=$seed lambda="$lam" theta=1 policy=ORIG
    done ;;
  e3)
    # Decision 36: B0, lambda-only (B1 under protocol E = 0.3 mu0), theta=d + FIFO, B4 (0.7 mu0, theta=d/2, LIFO),
    # two-phase reference (brake TP_LAM*mu0 for TP_HOLD s from ctl_on, then lambda=inf; theta=d/2, LIFO; variant
    # chosen on simulator validation seeds, mdp.md 8). Same S1-like setup as thetacheck. Output runs/e3_<cfg>_s<seed>.
    b=$(rps "$base_frac"); trig=$(python3 -c "print(1.5 / $base_frac)")
    common="base_rps=$b trig_mult=$trig d=1 K=1 T=300 ctl_on=90"
    l03=$(rps 0.3); l07=$(rps 0.7); lb=$(rps "${TP_LAM:?set TP_LAM (two-phase brake level x mu0)}")
    hold=${TP_HOLD:?set TP_HOLD (two-phase brake seconds)}
    for seed in ${2:-1 2 3 4 5}; do
      "$here/run_ctl.sh" "$heap" "$runs/e3_B0_s$seed"       $common seed=$seed
      "$here/run_ctl.sh" "$heap" "$runs/e3_lam0.3_s$seed"   $common seed=$seed lambda="$l03"
      "$here/run_ctl.sh" "$heap" "$runs/e3_thd_FIFO_s$seed" $common seed=$seed theta=1 policy=FIFO
      "$here/run_ctl.sh" "$heap" "$runs/e3_B4_s$seed"       $common seed=$seed lambda="$l07" theta=0.5 policy=LIFO
      "$here/run_ctl.sh" "$heap" "$runs/e3_TP_s$seed"       $common seed=$seed theta=0.5 policy=LIFO \
                                                            brake_lambda="$lb" brake_s="$hold"
    done ;;
  e4)
    # Decision 46: S4 client (d = 3 s, K = 4, backoff 0), same load and trigger as E3, controller on at 120 s
    # (cap of protocol E). B4 = lambda 0.7 mu0, theta = d/2 = 1.5 s, LIFO. Output runs/e4_<cfg>_s<seed>.
    b=$(rps "$base_frac"); trig=$(python3 -c "print(1.5 / $base_frac)")
    common="base_rps=$b trig_mult=$trig d=3 K=4 backoff=0 T=300 ctl_on=120"
    l07=$(rps 0.7)
    for seed in ${2:-1 2 3 4 5}; do
      "$here/run_ctl.sh" "$heap" "$runs/e4_B0_s$seed" $common seed=$seed
      "$here/run_ctl.sh" "$heap" "$runs/e4_B4_s$seed" $common seed=$seed lambda="$l07" theta=1.5 policy=LIFO
    done ;;
  *) sed -n '2,11p' "$0"; exit 1 ;;
esac
