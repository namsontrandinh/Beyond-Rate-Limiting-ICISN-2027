# Beyond-Rate-Limiting-ICISN-2027

Simulator, metrics and experiments for controlling (lambda, theta, p) against metastable failures.

```bash
python3 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
python -m pytest -q tests
python experiments/calibrate.py mu0      # load test -> results/calibration.json
python experiments/calibrate.py check    # acceptance criteria (a)(b)(c)
python experiments/sweep.py --seeds 20   # phase C grid -> results/sweep_fixed.csv
python experiments/plot_fig1.py          # figures/fig1_stuck_s1.pdf
python experiments/analyze_c.py results/sweep_fixed.csv            # tab_rq1.md, tab_rq2.md, heatmap
python experiments/recovery_region.py --sweep results/sweep_fixed.csv --seeds 10 --metric G_frac
# calibration against phase A runs (after jvm_testbed/phaseA/summarize.py)
python experiments/compare_sim_jvm.py RUN_DIR ...                  # fig_sim_vs_testbed.pdf
python experiments/fit_xi.py RUN_DIR ... --samples 300             # random search of xi params
# phase D (provisional MDP)
python experiments/collect_data.py --seeds 10 --out results/datasets/d_main.npz
python experiments/train_cql.py --data results/datasets/d_main.npz --algo cql --steps 50000 --out results/models/cql.d3
python experiments/evaluate.py --model results/models/cql.d3 --name B_CQL --seeds 20
# controlled JVM testbed: see jvm_testbed/controlled/README.md; metrics: experiments/jvm_metrics.py
```

Layout: `sim/` engine + config, `controllers/` B0-B3 (+ Delayed, exploratory), `metrics/` shared
metric module (sim and JVM logs), `scenarios/` S1-S6 + `service.yaml`, `experiments/`,
`jvm_testbed/` (Huang et al.'s original GC testbed, Apache-2.0, + phase A scripts), `results/`
(generated, never edited by hand), `figures/`.

`jvm_testbed/original/` is copied unmodified from https://github.com/lexiangh/Metastability
(Huang et al., "Metastable Failures in the Wild", OSDI 2022); see its LICENSE.

## Reproducing the paper tables and Figure 1

Paper names and code IDs: see the table at the top of `SUPPLEMENTARY.md` (e.g. Spike = S1, BestFixed = B4).
Run from the repository root with `export PYTHONPATH=$PWD:$PWD/experiments`; `pip install -r requirements.txt`.
CPU only; times are for 2 cores.

| Output | Command | Needs | Time |
|---|---|---|---|
| Fixed-configuration sweep (protocol E / P) | `python experiments/sweep.py --protocol E` (and `--protocol P`) | — | ~2 h each |
| Baselines and two-phase on test seeds | `python experiments/evaluate.py --fixed 0.7 0.5 LIFO --name B4 --split test --protocols E P`; `--aimd --name B2`; `--two-phase 0.6 40 --name TP_0.6x40` | — | ~10 min |
| **Table 2** (simulator, protocol E) | `python experiments/table2.py` | sweep E, `results/D/eval_test.csv` | seconds |
| Capacity ratio C in the simulator | `python experiments/capacity.py s0`, then `python experiments/capacity.py c2` | — | ~15 min |
| JVM runs (E2, E3, E4) | `jvm_testbed/controlled/sweep_ctl.sh thetacheck | e3 | e4` (see `jvm_testbed/controlled/README.md`) | Docker, PC | ~1–2.5 h |
| JVM metrics, validity check | `python experiments/jvm_metrics.py --mu0 262 jvm_testbed/controlled/runs/e3_* --out results/phaseE/e3_jvm_metrics.csv` | JVM runs | seconds |
| **Table 3** (simulator vs. JVM) | simulator column: `results/C2/capacity_C.csv` + `results/D/sim_thdFIFO_S1_C.csv`; JVM column: `results/phaseE/e3_jvm_metrics.csv` | above | — |
| Offline datasets | `python experiments/collect_data.py --seeds 8 --eps 0.1 0.2 --out results/datasets/d_main_part1.npz`, RH top-ups with `--seed-start 8` / `10`, `merge_datasets.py`; `--lam-only --seeds 16` for B6 | — | ~20 min each |
| Training (27 models) | `python experiments/train_grid.py --data-dir results/datasets --out-dir results/models --device cuda:0 --parallel 6` (Colab notebook: `colab/train_grid_colab.ipynb`) | datasets | ~4.5 h on Colab |
| Model selection (validation) | `python experiments/evaluate.py --model M.d3 --name NAME --split val` for each model | models | ~25 min |
| **Table 4** (RQ3, Holm test) | `python experiments/evaluate.py --model ... --split test --protocols E P` for the 9 selected models, then `python experiments/analyze_d.py` | above | ~30 min |
| E4 metrics (Retry scenario on the JVM) | `python experiments/e4_metrics.py jvm_testbed/controlled/runs` | E4 runs | seconds |
| Normalized score, bootstrap CI, online budget (decision 48.2–48.4) | `python experiments/muc48_scores.py` | sweep E/P, `results/D/eval_*.csv` | ~1 min |
| Fixed configs re-chosen on validation seeds (decision 49.2) | `python experiments/sweep.py --protocol E --split val --seeds 10 --scenarios S1 S2 S3 S4 S6 S7 --out results/phaseD/muc49_2_sweep_val_E.csv`, then `python experiments/muc49_2_select_val.py` | — | ~35 min |
| p99 latency, Q calibration, actions when stuck (decision 48.1, 48.5, 48.6, 49.3) | `python experiments/muc48_detail.py` (re-runs the protocol-E test episodes, checks G_frac against `eval_test.csv`), `python experiments/muc48_qcal.py`, then `python experiments/muc48_part2_tables.py --jvm-e3 DIR --jvm-e4 DIR` | models, datasets, JVM runs | ~70 min |
| Label sensitivity (decision 50) | `python experiments/muc50_label_sensitivity.py --jvm-e3 DIR --jvm-e4 DIR` | JVM runs | ~20 min |
| Number checks after the mock review (decision 52) | `python experiments/muc52_check.py` | sweep E, `results/D/eval_test.csv`, JVM metrics, `d_main.npz` | seconds |
| E5: AIMD on the JVM, Spike (decision 53) | `MU0=262 BASE=0.70 ./sweep_ctl.sh e5check`, then `e5`; `python experiments/e5_metrics.py jvm_testbed/controlled/runs --prefix e5_ --out results/phaseE/e5_aimd_jvm_metrics.csv --vs-e3` | Docker image `exp` | ~45 min |
| Checks after the advisor's review (decision 54) | `python experiments/muc54_checks.py --part 1 --jvm-e3 DIR --jvm-e4 DIR --jvm-e5 DIR`, `--part 2`, `--part 3` | sweep E, models, JVM runs | ~40 min |
| Adaptive LIFO + CoDel baseline (decision 57) | `python experiments/muc57_codel.py --stage check`, then `--stage val`, `--stage test`, `--stage directional` | — | ~40 min |
| **Figure 1** | `python experiments/fig1_jvm.py jvm_testbed/controlled/runs/e3_B0_s1 results/fig1_stuck_jvm.pdf` | E3 run | seconds |

Seed sets (`experiments/common.py`): test = C2 seeds `1000·(i+1)+k`, train = 200000+, validation = 300000+.
Bug log of the learning pipeline: `results/D/bug_log.md`.
