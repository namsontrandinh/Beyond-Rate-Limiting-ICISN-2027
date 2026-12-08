"""Decision 48.1 / 48.5 / 48.6 / 49.3 tables and the 48.6 figure, from results/phaseD/muc48_detail_*.csv(.gz)
(made by muc48_detail.py), the dataset d_main / d_lam, and the JVM logs of E3 / E4.

  python experiments/muc48_part2_tables.py --jvm-e3 DIR_WITH_e3_runs --jvm-e4 DIR_WITH_e4_runs
  -> results/phaseD/muc48_1_p99_sim.csv, muc48_1_p99_jvm.csv, muc48_5_qcal_episodes.csv,
     muc48_6_actions.csv, muc48_6_top5.csv, muc48_6_brake_release.csv, muc49_3_bc_unseen.csv,
     results/phaseD/fig_actions_stuck.pdf (paper names, appendix)
"""
import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import ROOT
from controllers.rl import GRID
from metrics import attempt_table, load_log

OUT = ROOT / "results/phaseD"
ORDER = ["S1", "S2", "S3", "S4", "S6", "S7", "S5"]
PAPER_S = {"S1": "Spike", "S2": "Long", "S3": "Slow", "S4": "Retry", "S6": "Burst", "S7": "NoRetry", "S5": "Unseen"}
PAPER_C = {"B1": "RateOnly", "B2": "AIMD", "B3": "DropOrig", "B4": "BestFixed", "TwoPhase": "TwoPhase",
           "CQL": "CQL", "B6": "CQL-Rate", "B7": "BC", "dataset": "dataset"}
fmt = lambda x: "inf" if np.isinf(x) else f"{x:g}"


def p99_sim(ep):
    ep = ep.assign(ctl=ep.controller.str.replace(r"_s\d$", "", regex=True))
    g = ep.groupby(["ctl", "scenario"])
    t = pd.DataFrame({"d": g.d.first(), "p99_all_median": g.p99_all.median(), "p99_useful_median": g.p99_useful.median(),
                      "p50_all_median": g.p50_all.median(), "share_late_mean": g.share_late.mean(),
                      "n_episodes": g.size()}).reset_index()
    t.to_csv(OUT / "muc48_1_p99_sim.csv", index=False)
    return t


def p99_jvm(dirs):
    rows = []
    for d in dirs:
        for r in sorted(Path(d).glob("e[34]_*")):
            p = dict(l.split("=", 1) for l in (r / "params.txt").read_text().splitlines() if "=" in l)
            on, T, dd = float(p["ctl_on"]), float(p["T"]), float(p["d"])
            a = attempt_table(load_log(r / "events.csv"))
            rr = a[(a.t_complete >= on) & (a.t_complete < T)].r.to_numpy()
            u = rr[rr <= dd]
            rows.append(dict(run=r.name, exp=r.name[:2], cfg=r.name.split("_", 1)[1].rsplit("_s", 1)[0], d=dd,
                             p99_all=float(np.percentile(rr, 99)) if len(rr) else np.nan,
                             p99_useful=float(np.percentile(u, 99)) if len(u) else np.nan,
                             share_late=float((rr > dd).mean()) if len(rr) else np.nan, n_completed=len(rr)))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "muc48_1_p99_jvm.csv", index=False)
    return df


def qcal(ep):
    q = ep[ep.Q_hat.notna()].assign(ctl=lambda x: x.controller.str.replace(r"_s\d$", "", regex=True))
    rows = []
    for (c, s), d in q.groupby(["ctl", "scenario"]):
        rows.append(dict(ctl=c, scenario=s, n=len(d), Q_hat=d.Q_hat.mean(), G_gamma=d.G_gamma.mean(),
                         G_gamma_tail=d.G_gamma_tail.mean(), ratio_Q_over_Gtail=d.Q_hat.mean() / d.G_gamma_tail.mean(),
                         ratio_Q_over_G=d.Q_hat.mean() / max(d.G_gamma.mean(), 1e-9),
                         corr_Q_G=d[["Q_hat", "G_gamma"]].corr().iloc[0, 1] if d.Q_hat.std() > 0 else np.nan,
                         share_Q_below_Gtail=float((d.Q_hat < d.G_gamma_tail).mean())))
    for c, d in q[q.scenario != "S5"].groupby("ctl"):
        rows.append(dict(ctl=c, scenario="6 train", n=len(d), Q_hat=d.Q_hat.mean(), G_gamma=d.G_gamma.mean(),
                         G_gamma_tail=d.G_gamma_tail.mean(), ratio_Q_over_Gtail=d.Q_hat.mean() / d.G_gamma_tail.mean(),
                         ratio_Q_over_G=d.Q_hat.mean() / d.G_gamma.mean(), corr_Q_G=d[["Q_hat", "G_gamma"]].corr().iloc[0, 1],
                         share_Q_below_Gtail=float((d.Q_hat < d.G_gamma_tail).mean())))
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "muc48_5_qcal_episodes.csv", index=False)
    return t


def actions(st):
    st = st.assign(ctl=st.controller.str.replace(r"_s\d$", "", regex=True))
    sets = {"meta1": st[st.meta == 1], "first60s": st[(st.t_rel >= 0) & (st.t_rel < 60)]}
    z = np.load(ROOT / "results/datasets/d_main.npz")
    zl = np.load(ROOT / "results/datasets/d_lam.npz")
    rows, top = [], []

    def add(ctl, subset, scen, lam, th, pol):
        n = len(lam)
        for var, v in (("lam", lam), ("theta", th), ("policy", pol)):
            for val, c in pd.Series(v).value_counts().items():
                rows.append(dict(ctl=ctl, subset=subset, scenario=scen, var=var,
                                 value=fmt(val) if var != "policy" else val, share=c / n, n_steps=n))
        combo = pd.Series([f"{fmt(a)}|{fmt(b)}|{c}" for a, b, c in zip(lam, th, pol)]).value_counts(normalize=True).head(5)
        for k, (val, sh) in enumerate(combo.items(), 1):
            top.append(dict(ctl=ctl, subset=subset, scenario=scen, rank=k, combo=val, share=sh, n_steps=n))

    for name, d in sets.items():
        for c, dc in d.groupby("ctl"):
            for s, ds in list(dc.groupby("scenario")) + [("all", dc[dc.scenario != "S5"])]:
                add(c, name, s, ds.lam.to_numpy(), ds.theta.to_numpy(), ds.policy.to_numpy())
    for lab, zz in (("dataset", z), ("dataset_lam", zl)):
        m = zz["meta_flag"] == 1
        g = np.array(GRID, dtype=object)[zz["actions"][m]]
        add(lab, "meta1", "all", g[:, 0].astype(float), g[:, 1].astype(float), g[:, 2])
    a, t = pd.DataFrame(rows), pd.DataFrame(top)
    a.to_csv(OUT / "muc48_6_actions.csv", index=False)
    t.to_csv(OUT / "muc48_6_top5.csv", index=False)
    # "limits the load and then releases it": lambda <= 0.5 mu0 in [t_on, t_on + 30) and >= 0.9 mu0 later
    br = []
    for (c, s, seed), d in st.groupby(["controller", "scenario", "seed"]):
        early = d[(d.t_rel >= 0) & (d.t_rel < 30)].lam
        late = d[d.t_rel >= 30].lam
        br.append(dict(controller=c, ctl=c.rsplit("_s", 1)[0], scenario=s, seed=seed,
                       brake=bool((early <= 0.5).any()), release=bool((late >= 0.9).any()),
                       brake_release=bool((early <= 0.5).any() and (late >= 0.9).any())))
    b = pd.DataFrame(br)
    bs = b.groupby(["ctl", "scenario"])[["brake", "release", "brake_release"]].sum().assign(
        n=b.groupby(["ctl", "scenario"]).size()).reset_index()
    bs.to_csv(OUT / "muc48_6_brake_release.csv", index=False)
    return a, t, bs


def bc_unseen(st):
    d = st[st.controller.str.startswith("B7") & (st.t_rel >= 0)]
    rows = []
    for s in ("S5", "S4", "S2"):
        ds = d[d.scenario == s]
        vc = ds.groupby(["lam", "theta", "policy"]).size() / len(ds)
        for (l, th, p), sh in vc.sort_values(ascending=False).head(5).items():
            rows.append(dict(scenario=s, lam=fmt(l), theta=fmt(th), policy=p, share=sh, n_steps=len(ds)))
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "muc49_3_bc_unseen.csv", index=False)
    return t


def figure(a):
    mpl.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 8,
                         "legend.fontsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    sub = a[(a.subset == "meta1") & (a.scenario == "all")]
    ctls = ["CQL", "B6", "B7", "dataset"]
    levels = {"lam": ["0.3", "0.5", "0.7", "0.9", "1.1", "inf"], "theta": ["0.5", "1", "inf"],
              "policy": ["FIFO", "ORIG", "LIFO"]}
    titles = {"lam": "rate limit λ (× μ0)", "theta": "max. queue age θ (× d)", "policy": "service order p"}
    cmaps = {"lam": plt.cm.Blues, "theta": plt.cm.Oranges, "policy": plt.cm.Greens}
    fig, axes = plt.subplots(1, 3, figsize=(4.80, 1.75), sharey=True, gridspec_kw=dict(wspace=0.12))
    for ax, var in zip(axes, levels):
        bottom = np.zeros(len(ctls))
        cols = cmaps[var](np.linspace(0.3, 0.9, len(levels[var])))
        for lv, col in zip(levels[var], cols):
            h = [sub[(sub.ctl == c) & (sub["var"] == var) & (sub.value == lv)].share.sum() for c in ctls]
            ax.bar(range(len(ctls)), h, bottom=bottom, color=col, width=0.75, label=lv, edgecolor="white", lw=0.5)
            bottom += h
        ax.set_xticks(range(len(ctls)), [PAPER_C[c] for c in ctls], rotation=35, ha="right")
        ax.set_title(titles[var], fontsize=8, pad=2)
        h_, l_ = ax.get_legend_handles_labels()
        if var == "lam":                      # row-wise order in 2 rows x 3 columns (legend fills columns first)
            h_, l_ = [h_[i] for i in (0, 3, 1, 4, 2, 5)], [l_[i] for i in (0, 3, 1, 4, 2, 5)]
        ax.legend(h_, l_, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.42),
                  frameon=False, handlelength=0.8, columnspacing=0.6, handletextpad=0.3)
    axes[0].set_ylabel("share of stuck steps")
    axes[0].set_ylim(0, 1)
    fig.subplots_adjust(left=0.09, right=0.99, top=0.88, bottom=0.42)
    fig.savefig(OUT / "fig_actions_stuck.pdf")
    fig.savefig("/tmp/fig_actions_stuck.png", dpi=300)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jvm-e3", required=True)
    ap.add_argument("--jvm-e4", required=True)
    a = ap.parse_args()
    ep = pd.read_csv(OUT / "muc48_detail_episodes.csv")
    st = pd.read_csv(OUT / "muc48_detail_steps.csv.gz")
    pd.set_option("display.width", 250)
    t = p99_sim(ep)
    print(t.pivot(index="ctl", columns="scenario", values="p99_all_median")[ORDER].round(2))
    j = p99_jvm([a.jvm_e3, a.jvm_e4])
    print(j.groupby(["exp", "cfg"])[["p99_all", "p99_useful", "share_late"]].median().round(3))
    print(qcal(ep).round(3).to_string(index=False))
    acts, top, bs = actions(st)
    print(bs.to_string(index=False))
    print(bc_unseen(st).round(3).to_string(index=False))
    figure(acts)


if __name__ == "__main__":
    main()
