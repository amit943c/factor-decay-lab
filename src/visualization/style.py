"""Chart styling configuration for publication-quality visuals."""

from typing import Any

import matplotlib.pyplot as plt
import matplotlib as mpl


PROFESSIONAL_PALETTE = [
    "#2E4057",  # dark navy
    "#048A81",  # teal
    "#8B5CF6",  # purple
    "#F97316",  # orange
    "#DC2626",  # red
    "#059669",  # green
    "#6366F1",  # indigo
    "#D97706",  # amber
    "#7C3AED",  # violet
    "#0891B2",  # cyan
]

DARK_PALETTE = [
    "#60A5FA",  # blue
    "#34D399",  # emerald
    "#FBBF24",  # amber
    "#F87171",  # red
    "#A78BFA",  # purple
    "#FB923C",  # orange
    "#2DD4BF",  # teal
    "#E879F9",  # fuchsia
    "#4ADE80",  # green
    "#38BDF8",  # sky
]


def setup_style(config: dict[str, Any]) -> None:
    """Configure matplotlib style for publication-quality charts.

    Args:
        config: Visualization configuration dictionary.
    """
    viz_config = config.get("visualization", {})
    dark_theme = viz_config.get("dark_theme", False)

    if dark_theme:
        plt.style.use("dark_background")
        _apply_dark_overrides()
    else:
        try:
            plt.style.use(viz_config.get("style", "seaborn-v0_8-whitegrid"))
        except OSError:
            plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "ggplot")
        _apply_light_overrides()

    # Common settings
    mpl.rcParams.update({
        "figure.figsize": tuple(viz_config.get("figsize", [12, 6])),
        "figure.dpi": viz_config.get("dpi", 150),
        "savefig.dpi": viz_config.get("dpi", 150),
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.2,
        "font.size": 11,
        "axes.titlesize": 14,
        "axes.labelsize": 12,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "figure.titlesize": 16,
    })


def _apply_light_overrides() -> None:
    """Light theme specific overrides."""
    mpl.rcParams.update({
        "axes.facecolor": "#FAFAFA",
        "figure.facecolor": "#FFFFFF",
        "axes.edgecolor": "#CCCCCC",
        "grid.color": "#E0E0E0",
        "grid.alpha": 0.7,
        "axes.prop_cycle": mpl.cycler(color=PROFESSIONAL_PALETTE),
    })


def _apply_dark_overrides() -> None:
    """Dark theme specific overrides."""
    mpl.rcParams.update({
        "axes.facecolor": "#1A1A2E",
        "figure.facecolor": "#0F0F1A",
        "axes.edgecolor": "#333355",
        "grid.color": "#333355",
        "grid.alpha": 0.5,
        "text.color": "#E0E0E0",
        "axes.labelcolor": "#E0E0E0",
        "xtick.color": "#AAAAAA",
        "ytick.color": "#AAAAAA",
        "axes.prop_cycle": mpl.cycler(color=DARK_PALETTE),
    })


def get_palette(config: dict[str, Any]) -> list[str]:
    """Get the appropriate color palette."""
    dark_theme = config.get("visualization", {}).get("dark_theme", False)
    return DARK_PALETTE if dark_theme else PROFESSIONAL_PALETTE
