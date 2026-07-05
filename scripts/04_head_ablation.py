from __future__ import annotations

import sys
import os
from pathlib import Path

import pandas as pd

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ioi_data import load_examples, project_root
from src.model_utils import load_model
from src.patching import ablate_heads_score
from src.visualization import ensure_dirs, save_bar


# Strongest heads from this project's attention-head patching run.
KEY_HEADS = [(8, 10), (9, 9), (8, 6), (7, 9), (7, 3)]
RANDOM_CONTROL_HEADS = [(0, 0), (1, 1), (2, 2), (3, 3), (4, 4)]


def main() -> None:
    root = project_root()
    ensure_dirs(root)
    model = load_model()
    examples = load_examples()

    rows = []
    for example in examples:
        key = ablate_heads_score(model, example, KEY_HEADS)
        key["condition"] = "key_heads"
        rows.append(key)

        control = ablate_heads_score(model, example, RANDOM_CONTROL_HEADS)
        control["condition"] = "random_control_heads"
        rows.append(control)

    df = pd.DataFrame(rows)
    df.to_csv(root / "results" / "head_ablation.csv", index=False, encoding="utf-8-sig")
    save_bar(
        df,
        x="template_id",
        y="drop",
        title="Logit-difference drop after head ablation",
        path=root / "figures" / "head_ablation.png",
    )
    print("Saved results/head_ablation.csv and figures/head_ablation.png")


if __name__ == "__main__":
    main()
