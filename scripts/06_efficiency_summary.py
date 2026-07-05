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
from src.visualization import ensure_dirs


def main() -> None:
    root = project_root()
    ensure_dirs(root)
    model = load_model()
    example = load_examples()[0]
    n_layers = model.cfg.n_layers
    n_heads = model.cfg.n_heads
    n_positions = model.to_tokens(example.clean_prompt).shape[1]

    rows = [
        {
            "experiment": "residual_patching",
            "patch_runs": n_layers * n_positions,
            "naive_cache_builds": n_layers * n_positions,
            "optimized_cache_builds": 1,
            "saved_cache_builds": n_layers * n_positions - 1,
            "reduction_ratio": (n_layers * n_positions - 1) / (n_layers * n_positions),
        },
        {
            "experiment": "head_patching",
            "patch_runs": n_layers * n_heads,
            "naive_cache_builds": n_layers * n_heads,
            "optimized_cache_builds": 1,
            "saved_cache_builds": n_layers * n_heads - 1,
            "reduction_ratio": (n_layers * n_heads - 1) / (n_layers * n_heads),
        },
    ]
    df = pd.DataFrame(rows)
    df.to_csv(root / "results" / "efficiency_summary.csv", index=False, encoding="utf-8-sig")
    print(df.to_string(index=False))
    print("\nSaved results/efficiency_summary.csv")


if __name__ == "__main__":
    main()
