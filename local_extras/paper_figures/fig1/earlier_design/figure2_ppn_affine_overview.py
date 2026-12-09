#!/usr/bin/env python3
"""Create Figure 2: PPN-Affine overview in PNG, PDF, and SVG formats."""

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


def add_section_label(ax, y, letter, label):
    """Add a restrained section label without enclosing the workflow."""
    ax.text(
        0.035,
        y,
        letter,
        ha="left",
        va="center",
        fontsize=10.2,
        fontweight="bold",
        color="white",
        bbox={
            "boxstyle": "round,pad=0.25,rounding_size=0.18",
            "facecolor": SECTION,
            "edgecolor": SECTION,
            "linewidth": 0.8,
        },
        zorder=5,
    )
    ax.text(
        0.066,
        y,
        label,
        ha="left",
        va="center",
        fontsize=9.6,
        fontweight="bold",
        color=SECTION,
        zorder=5,
    )


def build_figure():
    """Build and return the complete PPN-Affine overview figure."""
    fig, ax = plt.subplots(figsize=(14.0, 10.5), facecolor="white")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("auto")
    ax.axis("off")

    add_section_label(ax, 0.918, "A", "Neural-network inputs and backbone")

    pressure = draw_box(
        ax,
        (0.82, 0.832),
        (0.275, 0.105),
        "Pressure / timing",
        "hypsometric increment, elapsed time,\nevent statistics",
        facecolor=INPUT_FILL,
    )
    imu = draw_box(
        ax,
        (0.50, 0.832),
        (0.255, 0.105),
        "IMU summaries",
        "mean, standard deviation,\nRMS features",
        facecolor=INPUT_FILL,
    )
    sampling = draw_box(
        ax,
        (0.17, 0.832),
        (0.265, 0.105),
        "Sampling policy",
        "native, fixed-rate,\nrandom thinning",
        facecolor=INPUT_FILL,
    )

    feature = draw_box(
        ax,
        (0.50, 0.687),
        (0.255, 0.065),
        "34-D feature vector",
        facecolor=NETWORK_FILL,
    )
    encoder = draw_box(
        ax,
        (0.50, 0.570),
        (0.255, 0.100),
        "Encoder MLP",
        "34 → 64 → 64\nLayerNorm + SiLU",
        facecolor=NETWORK_FILL,
    )

    correction = draw_box(
        ax,
        (0.500, 0.425),
        (0.285, 0.095),
        "Correction head",
        "scale correction δ_s\ndrift-rate correction b",
        facecolor=NETWORK_FILL,
    )

    add_section_label(ax, 0.302, "B", "Physics-aware final combination")

    physics = draw_box(
        ax,
        (0.860, 0.205),
        (0.250, 0.115),
        "Physical quantities for\nfinal composition",
        "fixed hypsometric increment\nelapsed time",
        facecolor=PHYSICS_FILL,
        title_size=9.6,
    )
    combination = draw_box(
        ax,
        (0.500, 0.205),
        (0.385, 0.075),
        "Dimensionally structured combination",
        facecolor=PHYSICS_FILL,
        title_size=10.0,
    )
    estimate = draw_box(
        ax,
        (0.500, 0.075),
        (0.360, 0.082),
        "PPN-Affine window estimate",
        "Δh_PPN",
        facecolor=OUTPUT_FILL,
        linewidth=1.45,
        title_size=10.4,
        subtitle_size=9.2,
    )

    # Three modality inputs converge on the compact feature vector.
    draw_arrow(ax, sampling["bottom"], (0.445, feature["top"][1]))
    draw_arrow(ax, imu["bottom"], feature["top"])
    draw_arrow(ax, pressure["bottom"], (0.555, feature["top"][1]))

    # Pressure/timing also supplies the physical quantities used at the end.
    # This bypass descends vertically through the clear right-hand corridor.
    draw_arrow(
        ax,
        pressure["bottom"],
        (pressure["bottom"][0], physics["top"][1]),
    )

    # Neural-network backbone and its sole effective estimation head.
    draw_arrow(ax, feature["bottom"], encoder["top"])
    draw_arrow(ax, encoder["bottom"], correction["top"])

    # Correction and physical quantities are the only two effective inputs to
    # the dimensionally structured final composition.
    draw_arrow(ax, correction["bottom"], combination["top"])
    draw_arrow(
        ax,
        physics["left"],
        combination["right"],
    )
    draw_arrow(ax, combination["bottom"], estimate["top"], linewidth=1.55)

    fig.subplots_adjust(left=0.025, right=0.975, top=0.985, bottom=0.025)
    return fig


def main():
    output_dir = Path(__file__).resolve().parent
    fig = build_figure()

    common = {
        "bbox_inches": "tight",
        "pad_inches": 0.06,
        "facecolor": "white",
    }
    fig.savefig(output_dir / "figure2_ppn_affine_overview.png", dpi=300, **common)
    fig.savefig(output_dir / "figure2_ppn_affine_overview.pdf", **common)
    fig.savefig(output_dir / "figure2_ppn_affine_overview.svg", **common)
    plt.close(fig)

    print("Saved figure2_ppn_affine_overview.png/.pdf/.svg")


if __name__ == "__main__":
    main()
