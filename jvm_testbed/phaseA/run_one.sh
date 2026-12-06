#!/usr/bin/env bash
# Phase A: run Huang et al.'s ORIGINAL GCMetastability.java once, with pinned CPU/memory.
# Differences vs original run.sh (documented on purpose):
#   * docker run --cpus=2 --cpuset-cpus=1,5 -m 1g  (original: only -m=1g); 1,5 = one physical core + its HT sibling, like m5.large
#   * auto_detection is always 0: in the original code a "Success" run calls System.exit
#     before writing job.csv, so we would lose the data. Huang's criterion is recomputed
#     offline by summarize.py instead.
#   * -XX:+PrintCommandLineFlags is added so we know which GC the JVM picked (JDK 8 picks
#     SerialGC vs ParallelGC from the CPU/memory it sees). GC itself is NOT changed.
#   * each run writes into its own directory together with a params.txt.
#
# Usage: ./run_one.sh <rps> <trigger_ms> <exp_s> <heap e.g. 256m> <out_dir>
#   trigger_ms = 0   -> no trigger (use this for the load test / mu_0)
#   trigger_ms > 0   -> generator stalls trigger_ms, then the backlog is pushed at once (S6-like)
#   trigger_ms = -1  -> Huang's load-spike mode (5 stages: r, r+40, r, r-40, r-80)
set -euo pipefail

rps=$1; trig=$2; dur=$3; heap=$4; out=$5
image=${IMAGE:-exp}
cpus=${CPUS:-2}
cpuset=${CPUSET:-1,5}
here="$(cd "$(dirname "$0")" && pwd)"
src="$here/../original/GCMetastability.java"

mkdir -p "$out"
out="$(cd "$out" && pwd)"
if [[ -f "$out/job.csv" ]]; then echo "skip $out (job.csv exists)"; exit 0; fi

cat > "$out/params.txt" <<EOF
rps=$rps
trigger_ms=$trig
exp_s=$dur
heap=$heap
cpus=$cpus
cpuset=$cpuset
mem=1g
image=$image
host=$(hostname)
date=$(date -Is)
EOF

docker run --rm --cpus="$cpus" --cpuset-cpus="$cpuset" -m 1g \
  -v "$src":/gc_artifacts/GCMetastability.java:ro \
  -v "$out":/out \
  "$image" /bin/bash -c "
set -e
cd /gc_artifacts
javac -d . GCMetastability.java
java -XX:+PrintCommandLineFlags -version > /out/jvm_flags.txt 2>&1 || true
java -XX:MaxHeapSize=$heap -XX:+PrintCommandLineFlags -XX:+CrashOnOutOfMemoryError \
     -XX:+PrintGC -XX:+PrintGCDetails -XX:+PrintGCTimeStamps -XX:+PrintGCApplicationStoppedTime \
     -Xloggc:/out/gc.log GCMetastability $rps $trig $dur 0 > /out/stdout.log 2>&1 &
jpid=\$!
sleep 2
vmid=\$(jps | grep GCMetastability | awk '{print \$1}')
jstat -gcutil -t \$vmid 100 > /out/gc.csv || true
wait \$jpid || true
cp job.csv /out/job.csv 2>/dev/null || echo 'NO job.csv (crash/OOM?)' >> /out/stdout.log
chown -R $(id -u):$(id -g) /out
"
echo "done $out"
