"""E4 (decision 46): B0 and B4 under the S4 client on the JVM. Scores runs on [ctl_on, T), adds the decision-32
validity check, the first meta = 1 time, C_mid on [150, 180) and C_end on [270, 300) (S0_JVM = 100.4 ms).

  python experiments/e4_metrics.py jvm_testbed/controlled/runs   # -> results/phaseE/e4_s4_jvm_metrics.csv
"""
import sys
from pathlib import Path

import pandas as pd

from common import ROOT
from metrics import episode_metrics, first_meta_time, load_log, pre_trigger_check, service_median

MU0, S0 = 262.0, 0.1004


def params(r):
    return dict(l.split("=", 1) for l in (r / "params.txt").read_text().splitlines() if "=" in l)


rows = []
for r in sorted(Path(sys.argv[1]).glob("e4_*")):
    p = params(r); T = float(p["T"]); d = float(p["d"]); on = float(p["ctl_on"])
    log = load_log(r / "events.csv")
    m = episode_metrics(log, T, MU0, d, on, t_from=on)
    m.update(pre_trigger_check(log, T, MU0, d, 60.0, warmup=20))
    m["first_meta"] = first_meta_time(log, T, MU0, d)
    m["C_mid"] = service_median(log, 150, 180) / S0
    m["C_end"] = service_median(log, 270, 300) / S0
    rows.append({"run": r.name, "cfg": r.name.split("_")[1], "seed": int(p["seed"]), **m})
df = pd.DataFrame(rows)
df.to_csv(ROOT / "results/phaseE/e4_s4_jvm_metrics.csv", index=False)
print(df.groupby("cfg").agg(G_frac=("G_frac", "mean"), escaped=("recovered", "sum"), C_mid=("C_mid", "median"),
                            C_end=("C_end", "median"), first_meta=("first_meta", "median"), valid=("valid", "sum")).round(3))
