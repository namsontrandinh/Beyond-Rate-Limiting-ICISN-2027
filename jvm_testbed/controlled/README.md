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
