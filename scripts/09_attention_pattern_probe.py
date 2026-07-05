from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd
from transformer_lens import utils

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ioi_data import load_examples, project_root
from src.model_utils import load_model
from src.visualization import ensure_dirs, save_bar


KEY_HEADS = [(8, 10), (9, 9), (8, 6), (7, 9), (7, 3)]


def matching_positions(tokens_as_str: list[str], target: str) -> list[int]:
    stripped = target.strip()
    return [i for i, token in enumerate(tokens_as_str) if token.strip() == stripped]


def main() -> None:
    root = project_root()
    ensure_dirs(root)
    model = load_model()
    rows = []

    for example in load_examples():
        tokens = model.to_tokens(example.clean_prompt)
        _, cache = model.run_with_cache(tokens)
        token_strings = model.to_str_tokens(example.clean_prompt)
        correct_positions = matching_positions(token_strings, example.correct)
        incorrect_positions = matching_positions(token_strings, example.incorrect)
        query_pos = tokens.shape[1] - 1

        for layer, head in KEY_HEADS:
            pattern_name = utils.get_act_name("pattern", layer)
            pattern = cache[pattern_name][0, head, query_pos, :]
            correct_mass = float(pattern[correct_positions].sum().detach().cpu()) if correct_positions else 0.0
            incorrect_mass = float(pattern[incorrect_positions].sum().detach().cpu()) if incorrect_positions else 0.0
            rows.append(
                {
                    "template_id": example.template_id,
                    "head": f"L{layer}H{head}",
                    "query_position": query_pos,
                    "correct_name_attention": correct_mass,
                    "incorrect_name_attention": incorrect_mass,
                    "correct_minus_incorrect": correct_mass - incorrect_mass,
                    "tokenized_prompt": " | ".join(token_strings),
                }
            )

    df = pd.DataFrame(rows)
    df.to_csv(root / "results" / "attention_pattern_probe.csv", index=False, encoding="utf-8-sig")

    summary = (
        df.groupby("head", as_index=False)
        .agg(
            correct_name_attention=("correct_name_attention", "mean"),
            incorrect_name_attention=("incorrect_name_attention", "mean"),
            correct_minus_incorrect=("correct_minus_incorrect", "mean"),
        )
        .sort_values("correct_minus_incorrect", ascending=False)
    )
    summary.to_csv(root / "results" / "attention_pattern_probe_summary.csv", index=False, encoding="utf-8-sig")
    save_bar(
        summary,
        x="head",
        y="correct_minus_incorrect",
        title="Attention preference for correct IOI name",
        path=root / "figures" / "attention_pattern_probe.png",
    )
    print("Saved attention-pattern probe results and figure.")


if __name__ == "__main__":
    main()
