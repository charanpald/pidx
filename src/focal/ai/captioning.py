"""Generate a short photo caption using a verified local BLIP checkpoint."""

from __future__ import annotations

import importlib.util
import sys
import threading
from concurrent.futures import CancelledError
from pathlib import Path
from typing import TYPE_CHECKING

from PIL import Image

if TYPE_CHECKING:
    import torch


def caption_runtime_hint() -> str:
    """Describe how to enable caption inference when optional libraries are absent."""
    if all(
        importlib.util.find_spec(name) is not None
        for name in ("transformers", "torch", "safetensors")
    ):
        return ""
    if getattr(sys, "frozen", False):
        return "Caption generation requires a Python installation of pidx with the caption extra."
    return "Install pidx-photos[caption] to enable caption generation."


def generate_blip_caption(image: Image.Image, directory: Path, cancel: threading.Event) -> str:
    """Load only local safetensors and tokenizer files, then generate bounded English text."""
    try:
        import torch
        from transformers import BlipForConditionalGeneration, BlipProcessor, StoppingCriteria
    except (ImportError, OSError) as error:
        raise RuntimeError(
            caption_runtime_hint() or "Could not load the local BLIP runtime."
        ) from error

    class StopOnCancel(StoppingCriteria):
        """Stop BLIP at the next token when the user cancels the draft."""

        def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor, **kwargs: object) -> bool:
            """Return whether generation should end for this single image."""
            return cancel.is_set()

    if cancel.is_set():
        raise CancelledError
    processor = BlipProcessor.from_pretrained(str(directory), local_files_only=True)
    model = BlipForConditionalGeneration.from_pretrained(
        str(directory), local_files_only=True, use_safetensors=True
    ).eval()
    if cancel.is_set():
        raise CancelledError
    pixels = processor(images=image, return_tensors="pt")["pixel_values"]
    with torch.inference_mode():
        tokens = model.generate(
            pixel_values=pixels, max_new_tokens=40, stopping_criteria=[StopOnCancel()]
        )
    if cancel.is_set():
        raise CancelledError
    return str(processor.decode(tokens[0], skip_special_tokens=True)).strip()
