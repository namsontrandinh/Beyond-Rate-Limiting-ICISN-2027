#!/usr/bin/env bash
# Phase E: run the CONTROLLED testbed once in Docker (same image as phase A: Ubuntu 20.04 + JDK 8).
# Usage: ./run_ctl.sh <heap e.g. 256m> <out_dir> key=value ...
#   keys: base_rps T trig_start trig_dur trig_mult stall d K backoff lambda theta policy bucket_s seed
#   lambda in attempts/s (or inf), theta and d in seconds.
# Example (S1-like, B4-like config):
#   ./run_ctl.sh 256m runs/s1_b4_seed1 base_rps=176 trig_mult=1.875 lambda=inf theta=0.5 policy=LIFO seed=1
# Output: <out_dir>/events.csv (shared schema), gc.log, gc.csv (jstat), stdout.log, params.txt
set -euo pipefail
heap=$1; out=$2; shift 2
image=${IMAGE:-exp}; cpus=${CPUS:-2}; cpuset=${CPUSET:-1,5}
here="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$out"; out="$(cd "$out" && pwd)"
if [[ -f "$out/events.csv" ]]; then echo "skip $out"; exit 0; fi
{ echo "heap=$heap"; echo "cpus=$cpus"; echo "cpuset=$cpuset"; for kv in "$@"; do echo "$kv"; done; echo "date=$(date -Is)"; } > "$out/params.txt"

docker run --rm --cpus="$cpus" --cpuset-cpus="$cpuset" -m 1g \
  -v "$here/GCMetastabilityCtl.java":/gc_artifacts/GCMetastabilityCtl.java:ro \
  -v "$out":/out "$image" /bin/bash -c "
set -e
cd /gc_artifacts && javac -d . GCMetastabilityCtl.java
java -XX:MaxHeapSize=$heap -XX:+PrintCommandLineFlags -XX:+PrintGC -XX:+PrintGCDetails \
     -XX:+PrintGCTimeStamps -XX:+PrintGCApplicationStoppedTime -Xloggc:/out/gc.log \
     GCMetastabilityCtl $* out=/out/events.csv > /out/stdout.log 2>&1 &
jpid=\$!
sleep 2
vmid=\$(jps | grep GCMetastabilityCtl | awk '{print \$1}')
jstat -gcutil -t \$vmid 100 > /out/gc.csv || true
wait \$jpid || true
chown -R $(id -u):$(id -g) /out
"
echo "done $out"
