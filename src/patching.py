from __future__ import annotations

import os
from dataclasses import dataclass

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import torch
from transformer_lens import HookedTransformer
from transformer_lens import utils

from src.ioi_data import IOIExample
from src.metrics import logit_diff_from_logits, normalized_recovery


@dataclass
class PatchingContext:
    clean_tokens: torch.Tensor
    corrupted_tokens: torch.Tensor
    clean_cache: object
    corrupted_cache: object
    clean_score: float
    corrupted_score: float


def get_clean_corrupted_cache(model: HookedTransformer, example: IOIExample):
    clean_tokens = model.to_tokens(example.clean_prompt)
    corrupted_tokens = model.to_tokens(example.corrupted_prompt)
    clean_logits, clean_cache = model.run_with_cache(clean_tokens)
    corrupted_logits, corrupted_cache = model.run_with_cache(corrupted_tokens)
    clean_score = logit_diff_from_logits(model, clean_logits[0, -1, :], example.correct, example.incorrect)
    corrupted_score = logit_diff_from_logits(
        model,
        corrupted_logits[0, -1, :],
        example.correct,
        example.incorrect,
    )
    return clean_tokens, corrupted_tokens, clean_cache, corrupted_cache, clean_score, corrupted_score


def build_patching_context(model: HookedTransformer, example: IOIExample) -> PatchingContext:
    clean_tokens, corrupted_tokens, clean_cache, corrupted_cache, clean_score, corrupted_score = (
        get_clean_corrupted_cache(model, example)
    )
    return PatchingContext(
        clean_tokens=clean_tokens,
        corrupted_tokens=corrupted_tokens,
        clean_cache=clean_cache,
        corrupted_cache=corrupted_cache,
        clean_score=clean_score,
        corrupted_score=corrupted_score,
    )


def residual_patch_score(
    model: HookedTransformer,
    example: IOIExample,
    layer: int,
    position: int,
    context: PatchingContext | None = None,
) -> dict[str, float | int | str]:
    context = context or build_patching_context(model, example)
    act_name = utils.get_act_name("resid_pre", layer)

    def patch_hook(activation: torch.Tensor, hook):
        activation[:, position, :] = context.clean_cache[act_name][:, position, :]
        return activation

    patched_logits = model.run_with_hooks(context.corrupted_tokens, fwd_hooks=[(act_name, patch_hook)])
    patched_score = logit_diff_from_logits(model, patched_logits[0, -1, :], example.correct, example.incorrect)
    return {
        "template_id": example.template_id,
        "layer": layer,
        "position": position,
        "patched_logit_diff": patched_score,
        "clean_logit_diff": context.clean_score,
        "corrupted_logit_diff": context.corrupted_score,
        "normalized_recovery": normalized_recovery(patched_score, context.clean_score, context.corrupted_score),
    }


def head_patch_score(
    model: HookedTransformer,
    example: IOIExample,
    layer: int,
    head: int,
    context: PatchingContext | None = None,
) -> dict[str, float | int | str]:
    context = context or build_patching_context(model, example)
    act_name = utils.get_act_name("z", layer)

    def patch_hook(activation: torch.Tensor, hook):
        activation[:, :, head, :] = context.clean_cache[act_name][:, :, head, :]
        return activation

    patched_logits = model.run_with_hooks(context.corrupted_tokens, fwd_hooks=[(act_name, patch_hook)])
    patched_score = logit_diff_from_logits(model, patched_logits[0, -1, :], example.correct, example.incorrect)
    return {
        "template_id": example.template_id,
        "layer": layer,
        "head": head,
        "patched_logit_diff": patched_score,
        "clean_logit_diff": context.clean_score,
        "corrupted_logit_diff": context.corrupted_score,
        "normalized_recovery": normalized_recovery(patched_score, context.clean_score, context.corrupted_score),
    }


def patch_heads_score(
    model: HookedTransformer,
    example: IOIExample,
    heads: list[tuple[int, int]],
    context: PatchingContext | None = None,
) -> dict[str, float | str]:
    """Patch a group of attention heads from clean activations into corrupted run."""
    context = context or build_patching_context(model, example)
    by_layer: dict[int, list[int]] = {}
    for layer, head in heads:
        by_layer.setdefault(layer, []).append(head)

    hooks = []
    for layer, layer_heads in by_layer.items():
        act_name = utils.get_act_name("z", layer)

        def make_hook(name: str, head_ids: list[int]):
            def patch_hook(activation: torch.Tensor, hook):
                activation[:, :, head_ids, :] = context.clean_cache[name][:, :, head_ids, :]
                return activation

            return patch_hook

        hooks.append((act_name, make_hook(act_name, layer_heads)))

    patched_logits = model.run_with_hooks(context.corrupted_tokens, fwd_hooks=hooks)
    patched_score = logit_diff_from_logits(model, patched_logits[0, -1, :], example.correct, example.incorrect)
    return {
        "template_id": example.template_id,
        "heads": ",".join(f"L{layer}H{head}" for layer, head in heads),
        "clean_logit_diff": context.clean_score,
        "corrupted_logit_diff": context.corrupted_score,
        "steered_logit_diff": patched_score,
        "normalized_recovery": normalized_recovery(patched_score, context.clean_score, context.corrupted_score),
        "improvement_over_corrupted": patched_score - context.corrupted_score,
    }


def ablate_heads_score(
    model: HookedTransformer,
    example: IOIExample,
    heads: list[tuple[int, int]],
) -> dict[str, float | str]:
    tokens = model.to_tokens(example.clean_prompt)
    clean_logits = model(tokens)
    clean_score = logit_diff_from_logits(model, clean_logits[0, -1, :], example.correct, example.incorrect)

    hooks = []
    by_layer: dict[int, list[int]] = {}
    for layer, head in heads:
        by_layer.setdefault(layer, []).append(head)

    for layer, layer_heads in by_layer.items():
        act_name = utils.get_act_name("z", layer)

        def make_hook(head_ids: list[int]):
            def ablation_hook(activation: torch.Tensor, hook):
                activation[:, :, head_ids, :] = 0.0
                return activation

            return ablation_hook

        hooks.append((act_name, make_hook(layer_heads)))

    ablated_logits = model.run_with_hooks(tokens, fwd_hooks=hooks)
    ablated_score = logit_diff_from_logits(model, ablated_logits[0, -1, :], example.correct, example.incorrect)
    return {
        "template_id": example.template_id,
        "heads": ",".join(f"L{layer}H{head}" for layer, head in heads),
        "clean_logit_diff": clean_score,
        "ablated_logit_diff": ablated_score,
        "drop": clean_score - ablated_score,
    }
