from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def ensure_dirs(root: Path) -> None:
    (root / "results").mkdir(exist_ok=True)
    (root / "figures").mkdir(exist_ok=True)


def save_bar(df: pd.DataFrame, x: str, y: str, title: str, path: Path) -> None:
    plt.figure(figsize=(9, 4))
    sns.barplot(data=df, x=x, y=y)
    plt.title(title)
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def save_heatmap(
    matrix: pd.DataFrame,
    title: str,
    path: Path,
    xlabel: str,
    ylabel: str,
    center: float | None = 0.0,
) -> None:
    plt.figure(figsize=(10, 6))
    sns.heatmap(matrix, cmap="RdBu_r", center=center)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()
