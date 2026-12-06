"""Phase C analysis: RQ1 table, RQ2 (B4 vs B5) table + heatmap, Mann-Whitney U tests.

  python experiments/analyze_c.py results/sweep_fixed.csv [--outdir results] [--figdir figures]

Definitions:
  lambda-only  : theta = inf, p = FIFO (6 configs, includes B0 = lambda inf)
  B1           : best lambda-only config by mean G over TRAIN scenarios
  B4           : best of the 54 configs by mean G over TRAIN scenarios
  B5 (oracle)  : best of the 54 configs for EACH scenario (by mean G in that scenario)
  RQ1 table    : per scenario, best lambda-only vs best 3-variable config in THAT scenario
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import mannwhitneyu  # noqa: E402

TRAIN = ["S1", "S2", "S3", "S4", "S6", "S7"]
ORDER = ["S1", "S2", "S3", "S4", "S6", "S7", "S5"]


def pm(x, nd=3):
    x = pd.Series(x, dtype=float)
    return f"{x.mean():.{nd}f} ± {x.std(ddof=1) if len(x) > 1 else 0:.{nd}f}"


def rec_time(x):
    x = pd.Series(x, dtype=float)
    fin = x[np.isfinite(x)]
    if fin.empty:
        return "không hồi phục"
    s = f"{fin.mean():.1f} ± {fin.std(ddof=1) if len(fin) > 1 else 0:.1f}"
    return s + (f" ({len(fin)}/{len(x)})" if len(fin) < len(x) else "")


def mwu(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 2 or len(b) < 2 or (np.allclose(a, a[0]) and np.allclose(b, b[0]) and a[0] == b[0]):
        return float("nan")
    return float(mannwhitneyu(a, b, alternative="two-sided").pvalue)


def best(df, scen_list, configs=None):
    d = df[df["scenario"].isin(scen_list)]
    if configs is not None:
        d = d[d["config"].isin(configs)]
    g = d.groupby("config")["G"].mean().round(9).reset_index()
    # exact ties (theta/p never active) go to the simplest config: theta = inf, then FIFO
    g["complexity"] = (~g["config"].str.contains("_thinf_")).astype(int) + \
        (~g["config"].str.endswith("_FIFO")).astype(int)
    return g.sort_values(["G", "complexity"], ascending=[False, True]).iloc[0]["config"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sweep")
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--figdir", default=None)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    root = Path(__file__).resolve().parents[1]
    outdir = Path(a.outdir or root / "results")
    figdir = Path(a.figdir or root / "figures")
    outdir.mkdir(parents=True, exist_ok=True)
    figdir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(a.sweep)
    df = df[df["config"] != "B2_AIMD"].copy() if "B2_AIMD" in set(df["config"]) else df
    aimd = pd.read_csv(a.sweep).query("config == 'B2_AIMD'")
    lam_only = sorted(c for c in df["config"].unique() if c.endswith("_thinf_FIFO"))
    scens = [s for s in ORDER if s in set(df["scenario"])]
    n_seeds = df.groupby(["config", "scenario"]).size().min()

    # ---------------- RQ1
    lines = [f"# Bảng RQ1 ({n_seeds} seed/ô; G = request thành công/s; p = Mann–Whitney U hai phía trên G)", "",
             "| Kịch bản | Cấu hình | tỉ lệ hồi phục (meta) | healthy_at_end | recovery time (s) | G | G_frac | p |",
             "|---|---|---|---|---|---|---|---|"]
    for s in scens:
        d = df[df["scenario"] == s]
        c1 = best(df, [s], lam_only)
        c3 = best(df, [s])
        g1, g3 = d[d.config == c1], d[d.config == c3]
        p = mwu(g1["G"], g3["G"])
        for lab, c, g in (("chỉ λ", c1, g1), ("3 biến", c3, g3)):
            lines.append(f"| {s} | {lab}: `{c}` | {g['recovered'].mean():.2f} | {g['healthy_at_end'].mean():.2f} | "
                         f"{rec_time(g['recovery_time'])} | {pm(g['G'], 1)} | {pm(g['G_frac'])} | "
                         f"{'' if lab == 'chỉ λ' else ('n/a' if math.isnan(p) else f'{p:.3g}')} |")
        if not aimd.empty:
            g = aimd[aimd.scenario == s]
            lines.append(f"| {s} | B2 AIMD | {g['recovered'].mean():.2f} | {g['healthy_at_end'].mean():.2f} | "
                         f"{rec_time(g['recovery_time'])} | {pm(g['G'], 1)} | {pm(g['G_frac'])} | {mwu(g['G'], g3['G']):.3g} |")
    (outdir / f"tab_rq1{a.tag}.md").write_text("\n".join(lines) + "\n")

    # ---------------- RQ2
    b1 = best(df, TRAIN, lam_only)
    b4 = best(df, TRAIN)
    lines = [f"# RQ2: B4 (cố định tốt nhất trên train) so với B5 (oracle theo kịch bản), {n_seeds} seed", "",
             f"B1 = `{b1}`; B4 = `{b4}`", "",
             "| Kịch bản | B5 | G(B5) | G(B4) | G(B4)/G(B5) | G(B1) | p(B4 vs B5) |", "|---|---|---|---|---|---|---|"]
    for s in scens:
        d = df[df["scenario"] == s]
        b5 = best(df, [s])
        g4, g5, g1 = d[d.config == b4]["G"], d[d.config == b5]["G"], d[d.config == b1]["G"]
        p = mwu(g4, g5)
        lines.append(f"| {s}{' (test)' if s not in TRAIN else ''} | `{b5}` | {pm(g5, 1)} | {pm(g4, 1)} | "
                     f"{g4.mean() / g5.mean():.3f} | {pm(g1, 1)} | {'n/a' if math.isnan(p) else f'{p:.3g}'} |")
    (outdir / f"tab_rq2{a.tag}.md").write_text("\n".join(lines) + "\n")

    # heatmap: G normalised by the per-scenario best (B5), configs sorted by train mean
    m = df.groupby(["config", "scenario"])["G"].mean().unstack()[scens]
    norm = m / m.max(axis=0)
    norm = norm.loc[norm[[s for s in TRAIN if s in scens]].mean(axis=1).sort_values(ascending=False).index]
    fig, ax = plt.subplots(figsize=(3.6, 7.5))
    im = ax.imshow(norm.to_numpy(), aspect="auto", cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(scens)), scens, fontsize=7)
    ax.set_yticks(range(len(norm)), [c.replace("lam", "λ").replace("_th", " θ").replace("_", " ")
                                    for c in norm.index], fontsize=4.5)
    ax.tick_params(length=0)
    for i, c in enumerate(norm.index):
        if c in (b4, b1):
            ax.text(-0.6, i, "B4 ▶" if c == b4 else "B1 ▶", ha="right", va="center", fontsize=5,
                    transform=ax.transData, clip_on=False)
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
    cb.set_label("G / G(B5)", fontsize=7)
    cb.ax.tick_params(labelsize=6)
    fig.tight_layout()
    fig.savefig(figdir / f"fig_rq2_heatmap{a.tag}.pdf")
    fig.savefig(figdir / f"fig_rq2_heatmap{a.tag}.png", dpi=200)
    print((outdir / f"tab_rq1{a.tag}.md").read_text())
    print((outdir / f"tab_rq2{a.tag}.md").read_text())


if __name__ == "__main__":
    main()
