#!/usr/bin/env python3
"""Distribution of the ranking statistic R_a = nsigma - a log10(NMSE_eff) of the injected and noise searches.

One trigger per search (the selected Tsft of the hybrid selection). R_a is recomputed from nsigma and
NMSE_eff with the a of the threshold file (it matches the ranking_stat column). Both histograms are
normalised PDFs in log10 R_a (each has unit area), with the same log-spaced bins, so they can be compared
although there are ~180x more injections than noise searches. Vertical lines: thresholds t of the given
threshold files (R_a >= t is a candidate).

    python figures/fig_ranking_distribution.py --signal-csv <injected_campaign.csv> --noise-csv <search_results_noise.csv> \
        --threshold threshold_far1.json threshold_far3.json --output results/plots/fig_ranking_distribution.png
Output: the figure and a CSV with the two histograms (bin edges in R_a, PDF in log10 R_a).
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from _common import save, style_axis

BINS_PER_DECADE = 10
COLORS = {"signal": "#d4762c", "noise": "#202020"}
FAR_STYLES = ["--", ":"]


def ranking(path, a):
    df = pd.read_csv(path)
    ok = (pd.to_numeric(df["nmse_eff"], errors="coerce") > 0) & pd.to_numeric(df["nsigma"], errors="coerce").notna()
    df = df[ok]
    return (df["nsigma"].astype(float) - a * np.log10(df["nmse_eff"].astype(float))).to_numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--signal-csv", type=Path, required=True)
    parser.add_argument("--noise-csv", type=Path, required=True)
    parser.add_argument("--threshold", type=Path, nargs="+", required=True, help="threshold_far*.json (same a)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ylog", action="store_true", help="log y axis")
    args = parser.parse_args()

    thresholds = [json.loads(p.read_text()) for p in args.threshold]
    a = thresholds[0]["a"]
    assert all(t["a"] == a for t in thresholds), "thresholds with different a"
    r = {"signal": ranking(args.signal_csv, a), "noise": ranking(args.noise_csv, a)}
    assert all((v > 0).all() for v in r.values()), "R_a <= 0: log bins not valid"

    lo = np.floor(np.log10(min(v.min() for v in r.values())) * BINS_PER_DECADE) / BINS_PER_DECADE
    hi = np.ceil(np.log10(max(v.max() for v in r.values())) * BINS_PER_DECADE) / BINS_PER_DECADE
    edges = np.linspace(lo, hi, int(round((hi - lo) * BINS_PER_DECADE)) + 1)

    plt.rcParams.update({"font.size": 14, "axes.labelsize": 19, "xtick.labelsize": 17, "ytick.labelsize": 17})
    fig, ax = plt.subplots(figsize=(8, 5.6), constrained_layout=True)
    table = {"r_low": 10 ** edges[:-1], "r_high": 10 ** edges[1:]}
    names = {"signal": "Signal", "noise": "Noise"}
    for key in ("signal", "noise"):
        pdf, _ = np.histogram(np.log10(r[key]), bins=edges, density=True)
        table[f"pdf_{key}"] = pdf
        table[f"n_{key}"] = np.histogram(np.log10(r[key]), bins=edges)[0]
        ax.stairs(pdf, 10 ** edges, color=COLORS[key], lw=1.8, fill=False,
                  label=names[key])
        ax.stairs(pdf, 10 ** edges, color=COLORS[key], alpha=0.18 if key == "signal" else 0.10, fill=True)
    for t, ls in zip(thresholds, FAR_STYLES):
        far = round(100 * t["far_limit"])
        ax.axvline(t["t"], color="#b03a2e", ls=ls, lw=1.5, label=f"Threshold, FAR {far}%")
    ax.set_xscale("log")
    if args.ylog:
        ax.set_yscale("log")
    ax.set_xlabel(rf"$R_{{a}} = n_\sigma - {a:g}\,\log_{{10}}\mathrm{{NMSE}}_\mathrm{{eff}}$")
    ax.set_ylabel(r"PDF (per unit $\log_{10} R_a$)")
    style_axis(ax)
    ax.legend(loc="upper right", frameon=True, fontsize=13)
    save(fig, args.output, dpi=300)
    pd.DataFrame(table).to_csv(args.output.with_suffix(".csv"), index=False, float_format="%.6g")
    for key, v in r.items():
        print(f"{key}: {len(v)} searches, R_a median {np.median(v):.3g}; "
              + ", ".join(f"R_a >= {t['t']:.3g}: {np.mean(v >= t['t']):.3f}" for t in thresholds))


if __name__ == "__main__":
    main()
