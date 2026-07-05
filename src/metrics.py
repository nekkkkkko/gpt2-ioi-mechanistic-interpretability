from __future__ import annotations

import os

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import torch
from transformer_lens import HookedTransformer

from src.ioi_data import IOIExample
from src.model_utils import token_id


def final_token_logits(model: HookedTransformer, prompt: str) -> torch.Tensor:
    tokens = model.to_tokens(prompt)
    logits = model(tokens)
    return logits[0, -1, :]


def logit_diff_from_logits(
    model: HookedTransformer,
    logits: torch.Tensor,
    correct: str,
    incorrect: str,
) -> float:
    correct_id = token_id(model, correct)
    incorrect_id = token_id(model, incorrect)
    return float((logits[correct_id] - logits[incorrect_id]).detach().cpu())


def logit_diff(model: HookedTransformer, prompt: str, correct: str, incorrect: str) -> float:
    logits = final_token_logits(model, prompt)
    return logit_diff_from_logits(model, logits, correct, incorrect)


def normalized_recovery(patched: float, clean: float, corrupted: float) -> float:
    denom = clean - corrupted
    if abs(denom) < 1e-8:
        return 0.0
    return (patched - corrupted) / denom


def top_predictions(model: HookedTransformer, prompt: str, k: int = 10) -> list[tuple[str, float]]:
    logits = final_token_logits(model, prompt)
    probs = logits.softmax(dim=-1)
    values, indices = probs.topk(k)
    return [
        (model.to_string(int(token_id_)), float(prob.detach().cpu()))
        for token_id_, prob in zip(indices, values, strict=False)
    ]


def evaluate_example(model: HookedTransformer, example: IOIExample) -> dict[str, float | str]:
    clean = logit_diff(model, example.clean_prompt, example.correct, example.incorrect)
    corrupted = logit_diff(model, example.corrupted_prompt, example.correct, example.incorrect)
    return {
        "template_id": example.template_id,
        "clean_logit_diff": clean,
        "corrupted_logit_diff": corrupted,
        "clean_prompt": example.clean_prompt,
        "corrupted_prompt": example.corrupted_prompt,
        "correct": example.correct,
        "incorrect": example.incorrect,
    }
