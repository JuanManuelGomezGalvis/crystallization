"""Generate the Group 3 figures from the V8 CSVs only."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


INK, TEXT, GREEN = "#102A42", "#4C6172", "#06834F"
NAVY, GOLD, PALE = "#1458AB", "#B95D24", "#DDE6EB"


def read(path):
    with path.open(newline="") as src:
        return list(csv.DictReader(src))


def save(fig, out, stem):
    for fmt in ("png", "pdf"):
        fig.savefig(out/f"{stem}.{fmt}", dpi=190, facecolor="white")
    plt.close(fig)


def plot(out):
    predictions = read(out/"predictions.csv")
    metrics = {(r["evaluation"], r["method"]): r for r in read(out/"metrics.csv")}
    fields = [("d43_exp_um", "d43_um", r"Volume mean diameter  $d_{43}$  (µm)", "d43_mape_pct"),
              ("span_exp", "span_para_2022", "Span  (dimensionless)", "span_mape_pct")]
    for mode in ("held_out", "fit"):
        hold = mode == "held_out"
        title = "Predicting a missing concentration" if hold else "Fitting all six concentrations"
        intro = ("Each blue point uses five cases. Inner holdouts select the mixing model and penalty."
                 if hold else "Each line uses one kinetic vector for all six measurements at the mixer outlet.")
        series = ([("v7_log", "V7  /  log fit", GOLD, "s"),
                   ("nested", "V8  /  nested selection", NAVY, "D")] if hold else
                  [("v7_fit", "V7  /  common fit", GOLD, "s"),
                   ("s60_fit", "V8  /  common fit", NAVY, "D")])
        def subset(method):
            return sorted([r for r in predictions if r["evaluation"] == mode and r["method"] == method],
                          key=lambda r: float(r["metal_feed_mol_L"]))
        ref = subset("v6_mean")
        x = [float(r["metal_feed_mol_L"]) for r in ref]
        fig, axes = plt.subplots(1, 2, figsize=(12, 6.45))
        fig.subplots_adjust(left=.074, right=.965, bottom=.242, top=.655, wspace=.195)
        fig.text(.055, .926, "NMC811     /     GROUP 3     /     MIVM", fontsize=9.4, weight="bold", color=GREEN)
        fig.text(.964, .926, "Metal : NH₃   1 : 0.5      •      70 mL/min      •      121 ms",
                 fontsize=9.5, ha="right", color=TEXT)
        fig.text(.054, .847, title, fontsize=21, weight="bold", color=INK)
        fig.text(.055, .795, intro, fontsize=11, color=TEXT)
        handles = [Line2D([], [], color=GREEN, marker="o", markerfacecolor="white", mew=2,
                          markersize=8, linestyle="none", label="Measurement")]
        for _, name, color, marker in series:
            handles.append(Line2D([], [], color=color, marker=marker, markersize=6,
                                  linestyle="none" if hold else "-", label=name))
        fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(.975, .765),
                   ncol=3, frameon=False, handletextpad=.5, columnspacing=1.6,
                   labelcolor=INK, fontsize=10)
        for ax, (obs, pred, name, key) in zip(axes, fields):
            ax.set_title(name, loc="left", fontsize=11.4, color=INK, pad=11, weight="bold")
            ax.set_xscale("log")
            ax.set_xticks(x, labels=[f"{t:g}" for t in x])
            ax.set_xlim(.0072, 2.85)
            ax.minorticks_off()
            ax.set_axisbelow(True)
            ax.grid(axis="y", color=PALE, linewidth=.85)
            ax.grid(axis="x", color="#EDF1F3", linewidth=.7)
            ax.spines[:].set_visible(False)
            ax.tick_params(axis="both", colors=TEXT, length=0, pad=6, labelsize=10)
            ax.set_xlabel("Metal feed concentration (mol/L)", labelpad=8, color=TEXT)
            for i, (method, _, color, marker) in enumerate(series):
                y = [float(r[pred]) for r in subset(method)]
                ax.plot(x, y, marker=marker, markersize=6.6, markeredgecolor="white",
                        markeredgewidth=.6, color=color, linewidth=1.8,
                        linestyle="none" if hold else ("--" if i == 0 else "-"))
            ax.plot(x, [float(r[obs]) for r in ref], "o", markersize=10, markeredgewidth=1.9,
                    markerfacecolor="none", color=GREEN, zorder=5)
            if obs == "d43_exp_um":
                ax.set_ylim(0, max(115, ax.get_ylim()[1]+3))
            else:
                ax.set_ylim(min(.6, ax.get_ylim()[0]-.05), max(2.75, ax.get_ylim()[1]+.05))
            for j, (method, _, color, _) in enumerate(series):
                val = float(metrics[mode, method][key])
                ax.text(.002+.47*j, -.357, f"V{7+j}  MAPE   {val:.2f}%", transform=ax.transAxes,
                        fontsize=11, weight="bold", color=color)
        note = ("Six outer holdouts. The neural network and data-informed bounds remain fixed. "
                "Independent experiments are still needed." if hold else
                "Calibration errors reuse the observations. V8 pools outlet moments from two assumed mixing rates before computing size and span.")
        fig.text(.055, .03, note, fontsize=9.2, color=TEXT)
        save(fig, out, mode)

    methods = [("v6_mean", "V6   Neural mean"), ("v7_fit", "V7   Relative fit"),
               ("v7_log", "V7   Log fit"), ("s00_r4", "V8   Single rate, λ = 4"),
               ("s60_fit", "V8   Two rates, relative fit"),
               ("s60_r4", "V8   Two rates, λ = 4"), ("nested", "V8   Nested selection")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.1))
    fig.subplots_adjust(left=.288, right=.97, bottom=.154, top=.69, wspace=.16)
    fig.text(.045, .92, "NMC811     /     GROUP 3     /     MODEL COMPARISON", color=GREEN,
             weight="bold", fontsize=9.5)
    fig.text(.044, .833, "Joint error in calibration and prediction", color=INK,
             weight="bold", fontsize=20)
    fig.text(.045, .778, "Mean absolute percentage error across six concentrations. Diameter and span receive equal weight.",
             color=TEXT, fontsize=10.6)
    for i, (mode, title) in enumerate([("fit", "All six used for the fit"), ("held_out", "One held out at a time")]):
        ax = axes[i]
        ax.set_title(title, fontsize=12, weight="bold", color=INK, pad=12, loc="left")
        vals = [float(metrics[mode, k]["joint_mape_pct"]) for k, _ in methods]
        ys = np.arange(len(vals))
        ax.barh(ys, vals, height=.54, color=["#A1B3C2"]*3+["#7596BC", GOLD, "#4383C4", NAVY])
        for y, v in enumerate(vals):
            ax.text(v+.8, y, f"{v:.2f}%", fontsize=10.5, va="center", color=INK)
        ax.set_xlim(0, max(53, max(vals)+11))
        ax.set_yticks(ys, labels=[label if i == 0 else "" for _, label in methods])
        ax.set_xticks([0, 10, 20, 30, 40, 50])
        ax.grid(axis="x", color=PALE)
        ax.tick_params(axis="both", colors=TEXT, length=0, pad=8, labelsize=10.2)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.invert_yaxis()
    fig.text(.045, .043, "Two rates use 0.4× and 1.6× the nominal micromixing rate. Nested selection chooses among six settings inside each training fold.",
             color=TEXT, fontsize=9.4)
    save(fig, out, "joint_errors")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    plot(parser.parse_args().directory)
