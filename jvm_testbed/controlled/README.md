# Controlled GC testbed (phase E)

`GCMetastabilityCtl.java` is derived from Huang et al.'s `GCMetastability.java`
(https://github.com/lexiangh/Metastability, Apache-2.0, see `../original/LICENSE`).
Task body unchanged; adds client timeout/retry, seeded Poisson arrivals, token bucket (lambda),
queue-age drop (theta, on take + 100 ms sweep), FIFO/ORIG/LIFO, spike/stall triggers, and an event
log in the shared schema. Fixed configurations only.

```bash
# needs the phase A image "exp"
./run_ctl.sh 256m runs/s1_b0_1 base_rps=<0.8*mu0> trig_mult=1.875 seed=1
./run_ctl.sh 256m runs/s1_cfg_1 base_rps=<0.8*mu0> trig_mult=1.875 lambda=inf theta=0.5 policy=LIFO seed=1
python3 ../../experiments/jvm_metrics.py --mu0 <MU0> runs/*
```
Measure mu0 for THIS program first (trigger off: trig_mult=1, d large), it differs slightly from
the original program.

## Phase E steps (prepared 02/12)
* `ctl_on=<s>` (new): lambda / theta / policy act only from that time; before it the program behaves as B0.
  This is protocol E (escape) on the JVM. Default token-bucket depth is now `bucket_s=1` (decision 01/12).
1. `./sweep_ctl.sh loadtest` (~35 min), then `python3 ctl_loadtest_mu0.py runs` -> mu0_ctl.
2. `MU0=<mu0_ctl> ./sweep_ctl.sh thetacheck` (15 runs x ~6 min): B0, lambda-only 0.6 mu0, theta=d + FIFO,
   theta=d + LIFO, lambda 0.6 mu0 + theta=d + ORIG, all switched on at t = 90 s, 3 seeds.
   Then `python3 ../../experiments/jvm_metrics.py --mu0 <mu0_ctl> runs/tc_*`.
3. `final`: on 20/12, once the configurations of tab_jvm.md are fixed.
