"""Diagnostic figures for the PBM calibration CSV. Units and group markers follow the course files."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
import numpy as np

INK, MUTED, GREEN, NAVY, RUST = "#102D3B", "#516775", "#008149", "#174D84", "#B65223"
TRACES = [("mirror_mean", "Mirror mean", "#657983", (0, (4, 3))),
          ("refined", "Relative-error fit", NAVY, "-"),
          ("log_fit", "Log-error fit", RUST, (0, (6, 2, 1, 2)))]


def values(rows, key):
    return np.array([float(r[key]) for r in rows])


def save(fig, out, stem):
    fig.savefig(out/(stem+".png"), dpi=170, facecolor="white")
    fig.savefig(out/(stem+".pdf"), facecolor="white")
    plt.close(fig)


def outlet(groups, out):
    ref = groups["mirror_mean"]
    x = values(ref, "metal_feed_mol_L")
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 5.25))
    fig.subplots_adjust(left=.063, right=.972, top=.695, bottom=.185, wspace=.185)
    fig.text(.055, .91, "Group 3   /   Mixer outlet predictions", fontsize=17, weight="bold", color=INK)
    fig.text(.971, .915, "NMC811     |     1 : 0.5     |     70 mL/min     |     121 ms",
             ha="right", fontsize=10, color=MUTED)
    symbols = [Line2D([], [], color=GREEN, marker="o", markerfacecolor="white", mew=2,
                      markersize=7, linestyle="none", label="Experiment")]
    symbols += [Line2D([], [], color=color, linestyle=ls, lw=2, label=label)
                for _, label, color, ls in TRACES]
    fig.legend(handles=symbols, loc="upper left", bbox_to_anchor=(.05, .858),
               ncol=4, frameon=False, handlelength=3.1, labelcolor=INK, fontsize=10.4)
    for ax, obs, sim, label in [
            (axes[0], "d43_exp_um", "d43_um", r"Volume mean diameter  $d_{43}$  (µm)"),
            (axes[1], "span_exp", "span_para_2022", "Span  (dimensionless)")]:
        ax.set_title(label, loc="left", color=INK, weight="bold", pad=10, fontsize=12)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#DFE7E8", lw=.85)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, colors=INK, pad=5, labelsize=10)
        ax.set_xscale("log")
        ymax = max(values(ref, obs))
        for key, _, color, ls in TRACES:
            y = values(groups[key], sim)
            ax.plot(x, y, color=color, lw=2.2, linestyle=ls, marker="o", ms=3.8)
            ymax = max(ymax, max(y))
        ax.scatter(x, values(ref, obs), edgecolor=GREEN, facecolor="white", s=65, lw=2.1, zorder=5)
        ax.set_xticks(x, [f"{c:g}" for c in x])
        ax.set_xlim(x[0]/1.3, x[-1]*1.3)
        ax.set_ylim(0, 1.1*ymax)
        ax.minorticks_off()
        ax.set_xlabel("Metal feed (mol/L, log scale)", labelpad=8, color=INK)
    fig.text(.055, .037, "Six conditions used for identification. P018 averages two measurements. "
             "Lines connect simulated points.", fontsize=9.6, color=MUTED)
    save(fig, out, "outlet_comparison")


def omission(groups, out):
    reference = groups["mirror_mean"]
    cases = [r["case"] for r in reference]
    cols = ("d43_error_pct", "span_error_pct")
    fig = plt.figure(figsize=(11.8, 6.35))
    fig.text(.053, .914, "Group 3   /   Sensitivity to an omitted concentration",
             fontsize=17, weight="bold", color=INK)
    fig.text(.053, .853, "Each row shows the error at the concentration excluded from that fit. "
             "The network and parameter bounds stay fixed.", fontsize=10, color=MUTED)
    colors = LinearSegmentedColormap.from_list("signed", ["#20517F", "#F8FAFA", "#AD471F"])
    norm = TwoSlopeNorm(vmin=-80, vcenter=0, vmax=80)
    keys = ("omitted_mean", "omitted_fit", "omitted_log")
    for j, (field, title) in enumerate(zip(cols, ["Diameter error (%)", "Span error (%)"])):
        left = .183 + j*.411
        ax = fig.add_axes([left, .197, .356, .502])
        a = np.column_stack([values(groups[k], field) for k in keys])
        for i in range(len(cases)):
            for h in range(3):
                v = float(a[i, h])
                rgb = colors(norm(np.clip(v, -80, 80)))
                ax.add_patch(plt.Rectangle((h-.5, i-.5), 1, 1, facecolor=rgb, edgecolor="white", lw=2))
                ax.text(h, i, f"{v:+.1f}", va="center", ha="center",
                        color="white" if abs(v)>51 else INK, fontsize=11, weight="medium")
        ax.set(xlim=(-.5, 2.5), ylim=(5.5, -.5))
        ax.spines[:].set_visible(False)
        ax.set_xticks([0, 1, 2], ["Mean of five", "Relative fit", "Log fit"])
        ax.xaxis.tick_top()
        ticks = [f"{c}   /   {float(r['metal_feed_mol_L']):g} M" for c, r in zip(cases, reference)]
        ax.set_yticks(range(6), ticks if j == 0 else [""]*6)
        ax.tick_params(length=0, pad=8, labelsize=10, colors=INK)
        ax.set_title(title, fontsize=12, weight="bold", loc="left", pad=13, color=INK)
        for h, val in enumerate(np.mean(abs(a), axis=0)):
            ax.text(h, 6.05, f"{val:.2f}", color=INK, ha="center", va="center",
                    weight="bold", fontsize=11, clip_on=False)
        if j == 0:
            ax.text(-.58, 6.05, "MAPE (%)", ha="right", va="center", weight="bold",
                    color=INK, fontsize=10, clip_on=False)
    fig.text(.053, .054, "Blue indicates underprediction. Orange indicates overprediction. "
             "Color saturates at ±80%. MAPE uses absolute values.", color=MUTED, fontsize=9.6)
    save(fig, out, "omitted_concentrations")


def plot(groups, out):
    with plt.rc_context({"pdf.fonttype": 42, "font.family": "DejaVu Sans"}):
        outlet(groups, out)
        omission(groups, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    folder = parser.parse_args().directory
    with (folder/"comparison.csv").open(newline="", encoding="utf-8") as src:
        items = list(csv.DictReader(src))
    plot({name: sorted([r for r in items if r["candidate"] == name],
                       key=lambda r: float(r["metal_feed_mol_L"]))
          for name in {r["candidate"] for r in items}}, folder)
