from __future__ import annotations

import sys
import os
from pathlib import Path

import pandas as pd

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ioi_data import project_root, template_variants
from src.model_utils import load_model
from src.patching import ablate_heads_score, build_patching_context, head_patch_score
from src.visualization import ensure_dirs, save_bar


KEY_HEADS = [(8, 10), (9, 9), (8, 6), (7, 9), (7, 3)]


def main() -> None:
    root = project_root()
    ensure_dirs(root)
    model = load_model()
    examples = template_variants()

    rows = []
    for example in examples:
        context = build_patching_context(model, example)
        ablation = ablate_heads_score(model, example, KEY_HEADS)
        ablation["experiment"] = "key_head_ablation"
        rows.append(ablation)

        for layer, head in KEY_HEADS:
            patched = head_patch_score(model, example, layer, head, context=context)
            patched["experiment"] = f"patch_L{layer}H{head}"
            rows.append(patched)

    df = pd.DataFrame(rows)
    df.to_csv(root / "results" / "template_generalization.csv", index=False, encoding="utf-8-sig")

    ablation_df = df[df["experiment"] == "key_head_ablation"].copy()
    save_bar(
        ablation_df,
        x="template_id",
        y="drop",
        title="Key-head ablation across IOI prompt templates",
        path=root / "figures" / "template_generalization.png",
    )
    print("Saved results/template_generalization.csv and figures/template_generalization.png")


if __name__ == "__main__":
    main()
