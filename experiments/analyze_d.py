"""RQ3 analysis, fixed in advance in docs/mdp.md section 6.

H1: RL (CQL, the alpha chosen on validation, its 3 training seeds pooled: 20 test seeds x 3 = 60 episodes)
    > B4 (20 episodes; B4 is deterministic given the seed) on G, protocol E, one-sided Mann-Whitney U,
    per train scenario, Holm correction over the 6 train scenarios.
"RL wins" iff H1 is significant (Holm p < 0.05) in >= 4 of 6 train scenarios AND RL is not significantly
worse than B4 (reverse one-sided test, Holm) in any train scenario. S5 is reported, not counted.

  python experiments/analyze_d.py [--cql cql_a0.5] [--b6 b6_a0.5]
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from common import ROOT

TRAIN = ["S1", "S2", "S3", "S4", "S6", "S7"]
ORDER = TRAIN + ["S5"]


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for k, i in enumerate(o):
        run = max(run, (len(p) - k) * p[i])
        adj[i] = min(1.0, run)
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cql", default="cql_a0.5")
    ap.add_argument("--b6", default="b6_a0.5")
    a = ap.parse_args()
    d = pd.read_csv(ROOT / "results" / "D" / "eval_test.csv")
    grp = d.controller.copy()
    grp[d.controller.str.startswith(a.cql + "_s")] = "RL (CQL)"
    grp[d.controller.str.startswith(a.b6 + "_s")] = "B6 (CQL, lambda only)"
    grp[d.controller.str.match(r"^b7_s\d$")] = "B7 (BC)"
    grp = grp.replace({"B4": "B4", "B2": "B2 (AIMD)", "TP_0.6x40": "two-phase ref."})
    d["group"] = grp
    out = []
    for proto in ("E", "P"):
        x = d[d.protocol == proto]
        tab = x.groupby(["group", "scenario"]).agg(G=("G", "mean"), G_frac=("G_frac", "mean"),
                                                   G_sd=("G_frac", "std"), n=("G", "size"),
                                                   healthy=("healthy_at_end", "mean"), C=("C", "median"),
                                                   rec=("recovery_time", "median"), rej=("rejection_rate", "mean"))
        out.append((proto, tab))
    rows = []
    E = d[d.protocol == "E"]
    for s in ORDER:
        rl = E[(E.group == "RL (CQL)") & (E.scenario == s)].G
        b4 = E[(E.group == "B4") & (E.scenario == s)].G
        rows.append(dict(scenario=s, n_rl=len(rl), n_b4=len(b4), G_rl=rl.mean(), G_b4=b4.mean(),
                         p_greater=mannwhitneyu(rl, b4, alternative="greater").pvalue,
                         p_less=mannwhitneyu(rl, b4, alternative="less").pvalue))
    h = pd.DataFrame(rows)
    tr = h.scenario.isin(TRAIN)
    h.loc[tr, "holm_greater"] = holm(h.loc[tr, "p_greater"])
    h.loc[tr, "holm_less"] = holm(h.loc[tr, "p_less"])
    wins = int((h.loc[tr, "holm_greater"] < 0.05).sum())
    losses = int((h.loc[tr, "holm_less"] < 0.05).sum())
    verdict = "RL WINS" if wins >= 4 and losses == 0 else "RL DOES NOT WIN (negative result per mdp.md 6)"
    resdir = ROOT / "results" / "D"
    h.to_csv(resdir / "rq3_holm.csv", index=False)
    with open(resdir / "rq3_tables.md", "w") as f:
        for proto, tab in out:
            f.write(f"\n## Protocol {proto}: mean G_frac (20 test seeds; RL/B6/B7: 3 training seeds x 20)\n\n")
            f.write(tab.G_frac.unstack()[ORDER].round(3).to_markdown() + "\n")
            f.write(f"\n### Protocol {proto}: median C (capacity index)\n\n")
            f.write(tab.C.unstack()[ORDER].round(2).to_markdown() + "\n")
            f.write(f"\n### Protocol {proto}: share healthy at end\n\n")
            f.write(tab.healthy.unstack()[ORDER].round(2).to_markdown() + "\n")
        f.write("\n## H1: RL > B4 on G, protocol E (one-sided Mann-Whitney U, Holm over 6 train scenarios)\n\n")
        f.write(h.round(4).to_markdown(index=False) + "\n")
        f.write(f"\nTrain scenarios with H1 significant: {wins}/6; with RL significantly worse: {losses}/6 -> **{verdict}**\n")
    print((resdir / "rq3_tables.md").read_text())


if __name__ == "__main__":
    main()
