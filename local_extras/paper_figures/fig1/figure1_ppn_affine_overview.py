#!/usr/bin/env python3
"""Figure 1: original Measurement drawing helpers with horizontal MST panels.

Derived from the original editable figure2_ppn_affine_overview.py.
Uses the original palette, rounded boxes, arrow geometry, and DejaVu typography.
The panel arrangement and scientific labels implement the final MST revision.
"""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


# Publication-friendly typography and vector-output settings.
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.linewidth": 0.8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "mathtext.fontset": "dejavusans",
    }
)


INK = "#202124"
MUTED = "#5F6368"
SECTION = "#385D7A"
INPUT_FILL = "#F7F8FA"
NETWORK_FILL = "#EDF4F8"
PHYSICS_FILL = "#F7F3E8"
OUTPUT_FILL = "#E9F2ED"


def draw_box(
    ax,
    center,
    size,
    title,
    subtitle=None,
    *,
    facecolor="white",
    edgecolor=INK,
    linewidth=1.25,
    linestyle="solid",
    title_size=10.2,
    subtitle_size=8.1,
    title_weight="bold",
):
    """Draw a rounded box and return its boundary coordinates."""
    cx, cy = center
    width, height = size
    left = cx - width / 2
    bottom = cy - height / 2

    patch = FancyBboxPatch(
        (left, bottom),
        width,
        height,
        # pad=0 keeps the visible outline identical to the returned geometry,
        # so every arrow can start and finish exactly on a box boundary.
        boxstyle="round,pad=0,rounding_size=0.012",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=linewidth,
        linestyle=linestyle,
        joinstyle="round",
        zorder=3,
    )
    ax.add_patch(patch)

    if subtitle:
        ax.text(
            cx,
            cy + height * 0.185,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight=title_weight,
            color=INK,
            zorder=4,
        )
        ax.text(
            cx,
            cy - height * 0.155,
            subtitle,
            ha="center",
            va="center",
            fontsize=subtitle_size,
            color=MUTED,
            linespacing=1.22,
            zorder=4,
        )
    else:
        ax.text(
            cx,
            cy,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight=title_weight,
            color=INK,
            zorder=4,
        )

    return {
        "left": (left, cy),
        "right": (left + width, cy),
        "top": (cx, bottom + height),
        "bottom": (cx, bottom),
        "center": center,
    }


def draw_arrow(
    ax,
    start,
    end,
    *,
    color=INK,
    linewidth=1.35,
    linestyle="solid",
    connectionstyle="arc3,rad=0",
    mutation_scale=12,
):
    """Draw a clear directional arrow between two box boundaries."""
    arrow = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>",
        mutation_scale=mutation_scale,
        linewidth=linewidth,
        linestyle=linestyle,
        color=color,
        connectionstyle=connectionstyle,
        shrinkA=0,
        shrinkB=0,
        # A butt cap prevents the arrow tail from protruding into its source box.
        capstyle="butt",
        joinstyle="round",
        # Keep arrowheads visible where their tips meet a box outline.
        zorder=6,
    )
    ax.add_patch(arrow)
    return arrow


def add_section_label(ax, x, y, letter, label):
    """Original restrained badge and heading, positioned within each panel."""
    ax.text(x, y, letter, ha="left", va="center", fontsize=9.0,
            fontweight="bold", color="white",
            bbox={"boxstyle": "round,pad=0.25,rounding_size=0.18",
                  "facecolor": SECTION, "edgecolor": SECTION,
                  "linewidth": 0.8}, zorder=5)
    ax.text(x + 0.035, y, label, ha="left", va="center", fontsize=9.0,
            fontweight="bold", color=SECTION, linespacing=1.15, zorder=5)


def build_figure():
    fig, ax = plt.subplots(figsize=(7.5, 4.7), facecolor="white")
    ax.set(xlim=(0, 1), ylim=(0.055, 1.01))
    ax.axis("off")
    add_section_label(ax, 0.022, 0.966, "A",
                      "Measurement inputs and\nparameter estimation")
    add_section_label(ax, 0.646, 0.966, "B",
                      "Physics-aware\nfinal composition")
    # Whitespace separates the two conceptual groups; no enclosing flowchart.
    kw = dict(title_size=8.0, subtitle_size=7.6, linewidth=1.1)
    sampling = draw_box(ax, (0.104, 0.800), (0.172, 0.190),
                        "Sampling policy", "native, fixed-rate,\nrandom thinning",
                        facecolor=INPUT_FILL, **kw)
    imu = draw_box(ax, (0.297, 0.800), (0.174, 0.190),
                   "IMU summaries", "mean, standard\ndeviation,\nRMS features",
                   facecolor=INPUT_FILL, **kw)
    pressure = draw_box(ax, (0.495, 0.800), (0.184, 0.190),
                        "Pressure / timing",
                        "hypsometric increment,\nelapsed time,\nevent statistics",
                        facecolor=INPUT_FILL, title_size=7.9,
                        subtitle_size=7.2, linewidth=1.1)
    feature = draw_box(ax, (0.297, 0.615), (0.284, 0.078),
                       "34-D feature vector", facecolor=NETWORK_FILL,
                       title_size=8.4, linewidth=1.1)
    estimator = draw_box(ax, (0.297, 0.477), (0.284, 0.130),
                         "Parameter estimator (MLP)",
                         "34 → 64 → 64\nLayerNorm + SiLU",
                         facecolor=NETWORK_FILL, title_size=8.0,
                         subtitle_size=7.8, linewidth=1.1)
    corrections = draw_box(ax, (0.297, 0.305), (0.310, 0.150),
                           "Dimensional corrections",
                           r"scale correction $\delta_s$ (dimensionless)" "\n"
                           r"drift-rate correction $b$ (m s$^{-1}$)",
                           facecolor=NETWORK_FILL, title_size=8.2,
                           subtitle_size=7.5, linewidth=1.1)
    physical = draw_box(ax, (0.813, 0.800), (0.326, 0.190),
                        "Physical inputs",
                        r"fixed hypsometric increment $\Delta h_{\mathrm{hyp}}$" "\n"
                        r"elapsed time $\Delta t$",
                        facecolor=PHYSICS_FILL, title_size=8.8,
                        subtitle_size=7.8, linewidth=1.15)
    composition = draw_box(ax, (0.795, 0.305), (0.362, 0.190),
                           "Physics-aware composition",
                           r"$\Delta h_{\mathrm{PPN}}=(1+\delta_s)\Delta h_{\mathrm{hyp}}+b\Delta t$",
                           facecolor=PHYSICS_FILL, title_size=8.8,
                           subtitle_size=9.0, linewidth=1.35)
    estimate = draw_box(ax, (0.795, 0.115), (0.300, 0.110),
                        "Relative-height estimate", r"$\Delta h_{\mathrm{PPN}}$",
                        facecolor=OUTPUT_FILL, title_size=8.5,
                        subtitle_size=9.0, linewidth=1.35)
    draw_arrow(ax, sampling["bottom"], (0.220, feature["top"][1]),
               linewidth=1.05, mutation_scale=9)
    draw_arrow(ax, imu["bottom"], feature["top"], linewidth=1.05, mutation_scale=9)
    draw_arrow(ax, pressure["bottom"], (0.374, feature["top"][1]),
               linewidth=1.05, mutation_scale=9)
    draw_arrow(ax, feature["bottom"], estimator["top"], linewidth=1.05, mutation_scale=9)
    draw_arrow(ax, estimator["bottom"], corrections["top"], linewidth=1.05, mutation_scale=9)
    # Direct physical inputs bypass the parameter estimator.
    draw_arrow(ax, pressure["right"], physical["left"], linewidth=1.15, mutation_scale=9)
    draw_arrow(ax, (composition["top"][0], physical["bottom"][1]),
               composition["top"], linewidth=1.15, mutation_scale=10)
    ax.text(0.825, 0.562, "Direct physical inputs", fontsize=7.8,
            color=MUTED, ha="center", va="center", rotation=90,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 2})
    draw_arrow(ax, corrections["right"], composition["left"],
               linewidth=1.2, mutation_scale=10)
    ax.text(0.532, 0.345, r"Learned $\delta_s$, $b$", fontsize=7.8,
            color=MUTED, ha="center", va="center")
    draw_arrow(ax, composition["bottom"], estimate["top"],
               linewidth=1.2, mutation_scale=10)
    fig.subplots_adjust(left=0.015, right=0.985, bottom=0.015, top=0.985)
    return fig


def main():
    output_dir = Path(__file__).resolve().parent
    fig = build_figure()
    common = dict(bbox_inches="tight", pad_inches=0.045, facecolor="white")
    fig.savefig(output_dir / "figure1_ppn_affine_overview.pdf", **common,
                metadata={"Title": "PPN-Affine measurement model", "Author": ""})
    fig.savefig(output_dir / "figure1_ppn_affine_overview.svg", **common)
    fig.savefig(output_dir / "figure1_ppn_affine_overview.png", dpi=300, **common)
    plt.close(fig)
    print("Saved Figure 1 as vector PDF, SVG, and 300-dpi PNG.")


if __name__ == "__main__":
    main()
