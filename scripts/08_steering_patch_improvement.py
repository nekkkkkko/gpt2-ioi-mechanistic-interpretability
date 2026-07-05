from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ioi_data import load_examples, project_root
from src.model_utils import load_model
from src.patching import build_patching_context, patch_heads_score
from src.visualization import ensure_dirs, save_bar


KEY_HEADS = [(8, 10), (9, 9), (8, 6), (7, 9), (7, 3)]
RANDOM_CONTROL_HEADS = [(0, 0), (1, 1), (2, 2), (3, 3), (4, 4)]


def main() -> None:
    root = project_root()
    ensure_dirs(root)
    model = load_model()
    examples = load_examples()

    rows = []
    for example in examples:
        context = build_patching_context(model, example)

        key = patch_heads_score(model, example, KEY_HEADS, context=context)
        key["condition"] = "key_heads_clean_to_corrupted"
        rows.append(key)

        control = patch_heads_score(model, example, RANDOM_CONTROL_HEADS, context=context)
        control["condition"] = "random_heads_clean_to_corrupted"
        rows.append(control)

    df = pd.DataFrame(rows)
    df.to_csv(root / "results" / "steering_patch_improvement.csv", index=False, encoding="utf-8-sig")
    save_bar(
        df,
        x="template_id",
        y="improvement_over_corrupted",
        title="Inference-time steering: logit-difference improvement over corrupted run",
        path=root / "figures" / "steering_patch_improvement.png",
    )
    print("Saved steering improvement results and figure.")


if __name__ == "__main__":
    main()
