from __future__ import annotations

import os

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import torch
from transformer_lens import HookedTransformer


def get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def load_model() -> HookedTransformer:
    device = get_device()
    model = HookedTransformer.from_pretrained(
        "gpt2-small",
        device=device,
        fold_ln=False,
        center_unembed=False,
        center_writing_weights=False,
    )
    model.eval()
    return model


def token_id(model: HookedTransformer, token: str) -> int:
    ids = model.to_tokens(token, prepend_bos=False).squeeze(0).tolist()
    if len(ids) != 1:
        raise ValueError(f"Expected a single token for {token!r}, got ids={ids}")
    return int(ids[0])
