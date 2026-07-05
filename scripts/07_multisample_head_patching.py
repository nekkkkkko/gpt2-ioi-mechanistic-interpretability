from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd
from tqdm import tqdm

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ioi_data import load_examples, project_root
from src.model_utils import load_model
from src.patching import build_patching_context, head_patch_score
from src.visualization import ensure_dirs, save_heatmap


def main() -> None:
    root = project_root()
    ensure_dirs(root)
    model = load_model()
    examples = load_examples()

    rows = []
    for example in tqdm(examples, desc="IOI examples"):
        context = build_patching_context(model, example)
        for layer in range(model.cfg.n_layers):
            for head in range(model.cfg.n_heads):
                rows.append(head_patch_score(model, example, layer, head, context=context))

    df = pd.DataFrame(rows)
    df.to_csv(root / "results" / "multisample_head_patching.csv", index=False, encoding="utf-8-sig")

    summary = (
        df.groupby(["layer", "head"], as_index=False)
        .agg(
            mean_recovery=("normalized_recovery", "mean"),
            std_recovery=("normalized_recovery", "std"),
            min_recovery=("normalized_recovery", "min"),
            max_recovery=("normalized_recovery", "max"),
        )
        .sort_values("mean_recovery", ascending=False)
    )
    summary.to_csv(root / "results" / "multisample_head_patching_summary.csv", index=False, encoding="utf-8-sig")

    heatmap = summary.pivot(index="layer", columns="head", values="mean_recovery")
    save_heatmap(
        heatmap,
        title="Mean attention-head patching recovery across IOI examples",
        path=root / "figures" / "multisample_head_patching_heatmap.png",
        xlabel="Head",
        ylabel="Layer",
    )
    print("Saved multisample head-patching results and heatmap.")


if __name__ == "__main__":
    main()
