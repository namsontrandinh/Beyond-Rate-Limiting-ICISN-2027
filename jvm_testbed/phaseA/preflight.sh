#!/usr/bin/env bash
# Pre-flight check for the lab PC, BEFORE any Phase A run. Read-only: installs nothing, changes nothing.
#   ./preflight.sh          -> host checks (tools, Python libs, Docker, CPU, disk, load)
#   ./preflight.sh image    -> also checks the "exp" image: JDK 8, javac/jps/jstat, pinned docker run
# Prints PASS / WARN / FAIL per line and a fix hint. Exit code 1 if any FAIL.
set -uo pipefail
CPUSET=${CPUSET:-1,5}
IMAGE=${IMAGE:-exp}
here="$(cd "$(dirname "$0")" && pwd)"
fails=0; warns=0
pass() { printf '  PASS  %s\n' "$1"; }
warn() { printf '  WARN  %s\n        -> %s\n' "$1" "$2"; warns=$((warns+1)); }
fail() { printf '  FAIL  %s\n        -> %s\n' "$1" "$2"; fails=$((fails+1)); }

echo "== 1. Host tools"
for t in bash git python3 tmux; do
  if command -v "$t" >/dev/null; then pass "$t: $(command -v $t)"
  else fail "$t missing" "sudo apt install -y $t"; fi
done
python3 - <<'EOF' >/dev/null 2>&1 && pass "python3 >= 3.8 ($(python3 -V 2>&1))" || fail "python3 < 3.8" "Ubuntu 24.04 ships 3.12; check 'python3 -V'"
import sys; assert sys.version_info >= (3, 8)
EOF

echo "== 2. Python libraries for summarize.py (numpy, pandas, matplotlib)"
for m in numpy pandas matplotlib; do
  v=$(python3 -c "import $m; print($m.__version__)" 2>/dev/null)
  if [[ -n "$v" ]]; then pass "$m $v"
  else fail "$m missing" "sudo apt install -y python3-$m   (Ubuntu 24.04 blocks plain 'pip install'; use apt)"; fi
done
python3 -c "import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; plt.figure(); plt.savefig('/tmp/_pf.png')" 2>/dev/null \
  && pass "matplotlib can write PNG (headless)" || fail "matplotlib cannot save a PNG" "sudo apt install -y python3-matplotlib"

echo "== 3. Docker"
if ! command -v docker >/dev/null; then
  fail "docker not installed" "sudo apt install -y docker.io && sudo usermod -aG docker \$USER && newgrp docker"
else
  pass "docker client: $(docker --version)"
  if docker info >/dev/null 2>&1; then
    pass "docker daemon reachable without sudo"
    cg=$(docker info --format '{{.CgroupVersion}}' 2>/dev/null); pass "cgroup version: ${cg:-?}"
    docker info 2>/dev/null | grep -qi "no memory limit support" && fail "docker has no memory-limit support" "-m 1g would be ignored; tell Claude" || pass "memory limit (-m 1g) supported"
    docker info 2>/dev/null | grep -qi "no cpuset support" && fail "docker has no cpuset support" "--cpuset-cpus would be ignored; tell Claude" || pass "cpuset supported"
  elif sudo -n docker info >/dev/null 2>&1; then
    fail "docker works only with sudo" "sudo usermod -aG docker \$USER, then log out/in (or: newgrp docker)"
  elif ! systemctl is-active --quiet docker 2>/dev/null; then
    fail "docker daemon not running" "sudo systemctl enable --now docker"
  else
    fail "cannot talk to docker daemon" "groups | grep docker ; if missing: sudo usermod -aG docker \$USER && newgrp docker"
  fi
fi

echo "== 4. CPU (target CPUSET=$CPUSET = one physical core + its HT sibling)"
IFS=, read -r c1 c2 <<<"$CPUSET"
for c in $c1 $c2; do
  [[ "$(cat /sys/devices/system/cpu/cpu$c/online 2>/dev/null || echo 1)" == 1 ]] && pass "cpu$c online" || fail "cpu$c offline" "choose another CPUSET"
done
core1=$(lscpu -p=CPU,CORE | awk -F, -v c=$c1 '$1==c{print $2}')
core2=$(lscpu -p=CPU,CORE | awk -F, -v c=$c2 '$1==c{print $2}')
[[ -n "$core1" && "$core1" == "$core2" ]] && pass "cpu$c1 and cpu$c2 are HT siblings (core $core1), like m5.large" \
  || warn "cpu$c1/cpu$c2 are NOT siblings (cores $core1/$core2)" "not like m5.large; tell Claude before continuing"
gov=$(cat /sys/devices/system/cpu/cpu$c1/cpufreq/scaling_governor 2>/dev/null || echo unknown)
if [[ "$gov" == performance ]]; then pass "cpu governor: performance"
else warn "cpu governor: $gov (clock changes 2.2-3.9 GHz with load -> run-to-run noise)" \
  "echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor   (resets on reboot)"; fi
if [[ -r /sys/devices/system/cpu/cpufreq/boost ]]; then
  b=$(cat /sys/devices/system/cpu/cpufreq/boost)
  [[ "$b" == 0 ]] && pass "turbo boost off (stable clock)" \
    || warn "turbo boost on (clock depends on temperature / other cores)" "echo 0 | sudo tee /sys/devices/system/cpu/cpufreq/boost   (resets on reboot)"
fi

echo "== 5. Memory, disk, background load"
avail=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
(( avail >= 4000 )) && pass "RAM available ${avail} MB" || warn "RAM available only ${avail} MB" "close browsers/IDEs before runs"
disk=$(df -Pm "$here" | awk 'NR==2{print $4}')
(( disk >= 20000 )) && pass "disk free ${disk} MB (whole Phase A needs ~5 GB incl. image)" || warn "disk free ${disk} MB" "need >= 20 GB to be safe"
load=$(awk '{print $1}' /proc/loadavg)
python3 -c "import sys; sys.exit(0 if $load < 1.0 else 1)" && pass "load average (1 min) $load" \
  || warn "load average $load (something else is running)" "check: top -o %CPU ; stop it before measuring"
sleep 1  # let our own short-lived commands settle; ps itself is excluded below
top=$(ps -eo pid,pcpu,comm --sort=-pcpu | awk -v me=$$ 'NR>1 && $2>20 && $3!="ps" && $1!=me {printf "%s(%s%%) ", $3, $2}')
[[ -z "$top" ]] && pass "no process above 20% CPU" || warn "busy processes: $top" "stop them before runs"
command -v snap >/dev/null && snap refresh --time 2>/dev/null | grep -q "next" && echo "        info: snap auto-refresh exists; avoid running during updates (unattended-upgrades too)"

echo "== 6. Repo files"
for f in ../original/GCMetastability.java ../original/Dockerfile run_one.sh sweep.sh summarize.py; do
  [[ -f "$here/$f" ]] && pass "$f" || fail "$f missing" "git pull / check clone"
done
for f in run_one.sh sweep.sh ../controlled/run_ctl.sh; do
  [[ -x "$here/$f" ]] && pass "$f executable" || fail "$f not executable" "chmod +x phaseA/*.sh controlled/*.sh"
done
grep -q 'CPUSET:-1,5' "$here/run_one.sh" && pass "run_one.sh default CPUSET=1,5" || warn "run_one.sh default CPUSET is not 1,5" "apply the sed line from Claude, or export CPUSET=1,5"

if [[ "${1:-}" == image ]]; then
  echo "== 7. Image '$IMAGE' (needs: cd ../original && docker build -t exp .)"
  if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
    fail "image '$IMAGE' not built" "cd ../original && docker build -t exp . && cd ../phaseA"
  else
    pass "image '$IMAGE' exists"
    out=$(docker run --rm --cpus=2 --cpuset-cpus="$CPUSET" -m 1g "$IMAGE" /bin/bash -c '
      java -version 2>&1 | head -1
      for t in javac jps jstat python3; do command -v $t >/dev/null && echo "has:$t" || echo "no:$t"; done
      echo "nproc:$(nproc)"
      cat /sys/fs/cgroup/memory.max 2>/dev/null || cat /sys/fs/cgroup/memory/memory.limit_in_bytes 2>/dev/null
      java -XX:+PrintFlagsFinal -version 2>/dev/null | awk '"'"'/ Use(Serial|Parallel|ParallelOld|ConcMarkSweep|G1)GC / && $4=="true"{print $2}'"'"' | head -1' 2>&1)
    echo "$out" | sed 's/^/        | /'
    echo "$out" | grep -q '1\.8\.0' && pass "JDK 8 inside image" || fail "image is not JDK 8" "rebuild from original/Dockerfile"
    for t in javac jps jstat; do echo "$out" | grep -q "has:$t" && pass "$t in image" || fail "$t missing in image" "image needs openjdk-8-jdk (not jre)"; done
    echo "$out" | grep -q 'nproc:2' && pass "container sees 2 CPUs" || warn "container does not see 2 CPUs" "JVM sizing (GC threads) will differ from m5.large; tell Claude"
    echo "$out" | grep -qE '^1073741824$' && pass "memory limit 1 GiB applied" || warn "1 GiB limit not visible in container" "tell Claude"
    gc=$(echo "$out" | grep -oE 'Use[A-Za-z]+GC' | head -1)
    # JDK 8: on a non-server-class machine (< 2 GB visible) no Use*GC flag is set and HotSpot falls back to Serial
    echo "        info: JVM default GC in container = ${gc:-SerialGC (no Use*GC flag true -> JDK 8 fallback; confirm 'DefNew' in gc.log)}"
    javac_ok=$(docker run --rm -v "$here/../original/GCMetastability.java":/t/GCMetastability.java:ro "$IMAGE" \
      /bin/bash -c 'cd /tmp && javac -d . /t/GCMetastability.java && echo OK' 2>&1 | tail -1)
    [[ "$javac_ok" == OK ]] && pass "GCMetastability.java compiles in image" || fail "compile failed: $javac_ok" "send this output to Claude"
  fi
fi

echo
echo "Result: $fails FAIL, $warns WARN"
(( fails == 0 )) || exit 1
