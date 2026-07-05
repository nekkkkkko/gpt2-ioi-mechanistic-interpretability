from __future__ import annotations

import sys
import os
from pathlib import Path

import pandas as pd

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ioi_data import load_examples, project_root
from src.metrics import evaluate_example, top_predictions
from src.model_utils import load_model
from src.visualization import ensure_dirs, save_bar


def main() -> None:
    root = project_root()
    ensure_dirs(root)
    model = load_model()
    examples = load_examples()

    rows = [evaluate_example(model, example) for example in examples]
    df = pd.DataFrame(rows)
    df.to_csv(root / "results" / "baseline_results.csv", index=False, encoding="utf-8-sig")

    save_bar(
        df,
        x="template_id",
        y="clean_logit_diff",
        title="GPT-2-small IOI baseline logit difference",
        path=root / "figures" / "baseline_logit_diff.png",
    )

    first = examples[0]
    print("Prompt:", first.clean_prompt)
    print("Correct / incorrect:", repr(first.correct), repr(first.incorrect))
    print("Top predictions:")
    for token, prob in top_predictions(model, first.clean_prompt, k=10):
        print(f"{token!r}\t{prob:.4f}")
    print("\nSaved results/baseline_results.csv and figures/baseline_logit_diff.png")


if __name__ == "__main__":
    main()
