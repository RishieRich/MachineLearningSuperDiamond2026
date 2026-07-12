"""Consistent plotting defaults for educational notebooks."""

import matplotlib.pyplot as plt
import seaborn as sns


def set_plot_style() -> None:
    """Apply a readable, colourblind-friendly notebook style."""
    sns.set_theme(style="whitegrid", context="notebook", palette="colorblind")
    plt.rcParams.update({"figure.figsize": (9, 5), "figure.dpi": 110})
