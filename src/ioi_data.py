from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd


@dataclass(frozen=True)
class IOIExample:
    template_id: str
    clean_prompt: str
    corrupted_prompt: str
    correct: str
    incorrect: str


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def load_examples(path: str | Path | None = None) -> list[IOIExample]:
    csv_path = Path(path) if path else project_root() / "data" / "ioi_prompts.csv"
    rows = pd.read_csv(csv_path)
    return [
        IOIExample(
            template_id=str(row["template_id"]),
            clean_prompt=str(row["clean_prompt"]),
            corrupted_prompt=str(row["corrupted_prompt"]),
            correct=str(row["correct"]),
            incorrect=str(row["incorrect"]),
        )
        for _, row in rows.iterrows()
    ]


def template_variants() -> list[IOIExample]:
    return [
        IOIExample(
            template_id="original_store",
            clean_prompt="When John and Mary went to the store, John gave a bottle to",
            corrupted_prompt="When John and Mary went to the store, Mary gave a bottle to",
            correct=" Mary",
            incorrect=" John",
        ),
        IOIExample(
            template_id="lunch",
            clean_prompt="After John and Mary finished lunch, John handed the book to",
            corrupted_prompt="After John and Mary finished lunch, Mary handed the book to",
            correct=" Mary",
            incorrect=" John",
        ),
        IOIExample(
            template_id="office_sentence",
            clean_prompt="John and Mary were in the office. John passed the document to",
            corrupted_prompt="John and Mary were in the office. Mary passed the document to",
            correct=" Mary",
            incorrect=" John",
        ),
        IOIExample(
            template_id="garden",
            clean_prompt="In the garden, John and Mary talked before John gave the flower to",
            corrupted_prompt="In the garden, John and Mary talked before Mary gave the flower to",
            correct=" Mary",
            incorrect=" John",
        ),
    ]
