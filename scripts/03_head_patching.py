from __future__ import annotations

import sys
import os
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
    example = load_examples()[0]
    context = build_patching_context(model, example)

    rows = []
    for layer in tqdm(range(model.cfg.n_layers), desc="Attention layers"):
        for head in range(model.cfg.n_heads):
            rows.append(head_patch_score(model, example, layer, head, context=context))

    df = pd.DataFrame(rows)
    df.to_csv(root / "results" / "head_patching.csv", index=False, encoding="utf-8-sig")

    heatmap = df.pivot(index="layer", columns="head", values="normalized_recovery")
    save_heatmap(
        heatmap,
        title="Attention head activation patching on IOI",
        path=root / "figures" / "head_patching_heatmap.png",
        xlabel="Head",
        ylabel="Layer",
    )
    print("Saved results/head_patching.csv and figures/head_patching_heatmap.png")


if __name__ == "__main__":
    main()
