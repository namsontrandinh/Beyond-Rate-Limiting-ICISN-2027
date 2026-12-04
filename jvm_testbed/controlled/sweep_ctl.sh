#!/usr/bin/env bash
# Phase E sweeps on the CONTROLLED testbed (heap 256m, the heap the simulator is calibrated on).
# Sequential, resumable (a run with events.csv is skipped). Results in ./runs/<name>/.
#
#   ./sweep_ctl.sh loadtest ["R1 R2 ..."]   # step E1: mu0 of THIS program (no trigger, no retries, 150 s)
#        then: python3 ctl_loadtest_mu0.py runs
#   MU0=<mu0_ctl> ./sweep_ctl.sh thetacheck # step E2: does theta + FIFO help ESCAPE? (protocol E, ctl_on)
#   MU0=<mu0_ctl> ./sweep_ctl.sh final      # step E3 (20/12): configs x scenarios x 5 seeds — filled in
#                                           #   once the writing chat fixes the 4 configs (tab_jvm.md)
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
  final)
    echo "final: configurations not fixed yet (writing chat, tab_jvm.md). Ask the code chat for this step."; exit 1 ;;
  *) sed -n '2,11p' "$0"; exit 1 ;;
esac
