# metastable-control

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
