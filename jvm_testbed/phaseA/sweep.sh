#!/usr/bin/env bash
# Phase A sweeps. Run step by step; each step is resumable (finished runs are skipped).
#   ./sweep.sh loadtest            # step 1: find mu_0 (no trigger)
#   ./sweep.sh grid  "R1 R2 ..."   # step 2: RPS x trigger duration, heap 256m and 384m
#   ./sweep.sh repeat RPS TRIG HEAP N   # step 3: N repetitions of one point (boundary / stuck / recover)
# Results go to ./runs/<name>/ ; afterwards run: python3 summarize.py runs
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
runs="$here/runs"; mkdir -p "$runs"

case "${1:-}" in
  loadtest)
    # 150 s total; ~120 s of Poisson load after warm-up. Wide range on purpose:
    # the PC CPU is unknown, Huang's m5.large reference point was ~220 RPS.
    for rps in ${2:-100 150 200 250 300 350 400 450 500}; do
      for heap in ${HEAPS:-256m 384m}; do
        "$here/run_one.sh" "$rps" 0 150 "$heap" "$runs/load_r${rps}_h${heap}"
      done
    done ;;
  grid)
    # trigger durations in ms (Huang Fig. 4c goes up to 40 s); 300 s per run (slow drains need time to be told apart from stuck)
    rps_list=${2:?give RPS list, e.g. "0.5mu 0.6mu ... 0.9mu" as numbers}
    for heap in ${HEAPS:-256m 384m}; do
      for rps in $rps_list; do
        for trig in ${TRIGS:-1000 3000 5000 10000 20000 40000}; do
          "$here/run_one.sh" "$rps" "$trig" 300 "$heap" "$runs/grid_r${rps}_t${trig}_h${heap}"
        done
      done
    done ;;
  repeat)
    rps=$2; trig=$3; heap=$4; n=${5:-3}
    for i in $(seq 1 "$n"); do
      "$here/run_one.sh" "$rps" "$trig" 600 "$heap" "$runs/rep_r${rps}_t${trig}_h${heap}_${i}"
    done ;;
  *) sed -n '2,7p' "$0"; exit 1 ;;
esac
