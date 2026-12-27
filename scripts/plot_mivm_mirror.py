"""Plot the Group 3 diagnostics from the CSVs of a completed run."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

INK, MUTED, GREEN, NAVY, AMBER = "#142f41", "#4d6470", "#00844f", "#255d89", "#b45120"


def style(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e1e9ec", lw=.85)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, colors=INK, pad=5, labelsize=10)


def diagnostics(directory):
    metrics = pd.read_csv(directory/"metrics.csv")
    history = pd.read_csv(directory/"history.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.6, 4.6))
    fig.subplots_adjust(left=.065, right=.97, top=.75, bottom=.22, wspace=.23)
    fig.text(.055, .89, "Group 3   /   Inverse model diagnostics", color=INK, fontsize=17, weight="bold")
    for ax in (a, b):
        style(ax)
    a.set_title("Validation loss by fold", loc="left", color=INK, pad=14, weight="bold")
    for fold, row in history.groupby("fold"):
        line, = a.plot(row.epoch, row.val_loss, lw=1.5, label=str(fold))
        best = row.loc[row.val_loss.idxmin()]
        a.scatter(best.epoch, best.val_loss, color=line.get_color(), s=26, zorder=4)
    a.legend(frameon=False, ncol=3, fontsize=9, loc="upper right")
    a.set_xlabel("Epoch")
    a.set_ylabel("MAE on scaled parameters")
    b.set_title("Error on held-out kinetic sets", loc="left", color=INK, pad=14, weight="bold")
    t = np.arange(len(metrics))
    b.bar(t-.19, metrics.range_mae_pct, width=.37, color=NAVY, label="Network")
    b.bar(t+.19, metrics.median_range_mae_pct, width=.37, color="#a9bac4", label="Training median")
    b.set_xticks(t, metrics.parameter)
    b.set_ylabel("MAE / parameter range (%)")
    b.set_ylim(0, metrics[["range_mae_pct", "median_range_mae_pct"]].max().max()*1.28)
    b.legend(ncol=2, loc="upper right", frameon=False, fontsize=9)
    fig.text(.055, .055, "Dots indicate the best validation epoch. Each kinetic set contributes six rows and is tested once.",
             fontsize=10, color=MUTED)
    fig.savefig(directory/"diagnostics.png", dpi=155)
    plt.close(fig)


def comparison(directory):
    ex = pd.read_csv(directory/"experimental_predictions.csv")
    pbm = pd.read_csv(directory/"pbm_validation.csv")
    span_col = "span_para_2022" if "span_para_2022" in pbm else "span_lognormal"
    df = ex.merge(pbm[["case", "d43_um", span_col]], on="case",
                  suffixes=("_exp", "_model"), validate="one_to_one").sort_values("metal_feed_mol_L")
    x = df.metal_feed_mol_L.to_numpy()
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 5))
    fig.subplots_adjust(left=.07, right=.967, top=.715, bottom=.205, wspace=.21)
    fig.text(.06, .898, "Group 3   /   NMC811 at the mixer outlet", color=INK, fontsize=17, weight="bold")
    fig.text(.06, .817, "70 mL/min    •    121 ms    •    Metal to ammonia 1 to 0.5",
             fontsize=10.5, color=MUTED)
    handles = [Line2D([], [], color=GREEN, marker="o", markerfacecolor="white", mew=1.7,
                      linestyle="none", label="Experiment"),
               Line2D([], [], color=GREEN, marker="o", label="PBM with mean parameters")]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(.975, .88),
               ncol=2, frameon=False, labelcolor=INK, fontsize=10)
    for a, obs, sim, label in [
        (axes[0], "d43_um_exp", "d43_um_model", "Volume mean diameter (µm)"),
        (axes[1], "span", span_col, "Span")]:
        style(a)
        a.set_title(label, loc="left", pad=12, color=INK, weight="bold")
        a.set_xscale("log")
        a.plot(x, df[sim], "o-", color=GREEN, ms=6, lw=1.9)
        a.scatter(x, df[obs], facecolors="white", edgecolors=GREEN, s=66, lw=2, zorder=4)
        a.set_xticks(x, [f"{v:g}" for v in x])
        a.set_xlim(x[0]/1.3, x[-1]*1.3)
        a.set_ylim(0, 1.12*max(df[obs].max(), df[sim].max()))
        a.minorticks_off()
        a.set_xlabel("Metal feed (mol/L, logarithmic scale)", color=INK, labelpad=8)
    fig.text(.06, .055, "P018: mean of two measurements. Span: "+("Para et al. (2022), m0/m3/m4." if span_col == "span_para_2022" else "legacy volume-moment closure."),
             color=MUTED, fontsize=10)
    fig.savefig(directory/"group3_pbm.png", dpi=155)
    plt.close(fig)


def plot_run(directory):
    diagnostics(directory)
    if (directory/"pbm_validation.csv").exists():
        comparison(directory)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    plot_run(parser.parse_args().directory)
