"""Common vision-language model interface.

Every backend returns, per call: generated texts, optional token
log-probabilities computed from RAW logits (before temperature/top-p warping,
so they reflect the model's own distribution), optional first-step
log-probabilities for candidate answers, optional pooled hidden states,
generated-token counts, wall-clock latency and peak GPU memory.

Not every model exposes internals: capabilities are declared per backend and
callers must check them (``supports``) instead of assuming.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from typing import Any, Iterator

from PIL import Image


@dataclass
class GenerationConfig:
    max_new_tokens: int = 16
    do_sample: bool = False                 # False = deterministic greedy decoding
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int | None = None
    num_return_sequences: int = 1
    seed: int | None = None
    return_token_logprobs: bool = True
    return_hidden_states: bool = False      # mean-pooled last-layer states of generated tokens
    candidate_answers: list[str] | None = None   # e.g. ["yes", "no"]: first-step log-probs
    system_prompt: str | None = None
    prompt_template: str = "{question}"
    max_image_side: int | None = 768        # bounds visual tokens / memory
    # "cap": shrink only if the longest side exceeds max_image_side (never upsample);
    # "exact": resize so the longest side equals max_image_side (upsampling allowed).
    image_resize: str = "cap"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class GenerationOutput:
    text: str
    n_generated_tokens: int
    token_logprobs: list[float] | None = None
    sequence_logprob: float | None = None
    mean_token_logprob: float | None = None
    min_token_logprob: float | None = None
    candidate_logprobs: dict[str, float] | None = None
    hidden_state: list[float] | None = None


@dataclass
class GenerationResult:
    outputs: list[GenerationOutput]
    model_name: str
    model_revision: str | None
    prompt_tokens: int
    latency_s: float
    peak_gpu_memory_mb: float | None
    n_inference_calls: int = 1
    config: dict[str, Any] = field(default_factory=dict)
    # end-to-end wall time incl. image resizing, chat templating and tokenization
    # (latency_s covers model.generate only)
    total_latency_s: float | None = None
    image_size: tuple[int, int] | None = None   # (width, height) actually fed to the processor
    visual_tokens: int | None = None             # image placeholder tokens in the prompt (None: not measurable)

    @property
    def generated_tokens(self) -> int:
        return sum(o.n_generated_tokens for o in self.outputs)


def prepare_image(image: Image.Image, max_side: int | None, mode: str = "cap") -> Image.Image:
    """Resize an image according to GenerationConfig.max_image_side / image_resize.

    The aspect ratio is always preserved; bicubic resampling.
    """
    if max_side is None:
        return image
    if mode not in {"cap", "exact"}:
        raise ValueError(f"image_resize must be 'cap' or 'exact', got {mode!r}")
    w, h = image.size
    longest = max(w, h)
    if longest == max_side or (mode == "cap" and longest < max_side):
        return image
    scale = max_side / longest
    new = (max(1, round(w * scale)), max(1, round(h * scale)))
    return image.resize(new, Image.Resampling.BICUBIC)


class VisionLanguageModel(ABC):
    name: str = "abstract"
    revision: str | None = None
    capabilities: dict[str, bool] = {"token_logprobs": False, "hidden_states": False, "candidate_logprobs": False}

    def supports(self, capability: str) -> bool:
        return bool(self.capabilities.get(capability, False))

    @abstractmethod
    def generate(self, image: Image.Image | None, question: str, config: GenerationConfig) -> GenerationResult:
        """Run one inference call (possibly returning several sampled sequences)."""

    def unload(self) -> None:  # pragma: no cover - backend specific
        """Release GPU/CPU memory (sequential model loading)."""


@contextmanager
def measure_cost() -> Iterator[dict[str, float | None]]:
    """Measure wall-clock latency and peak CUDA memory of the enclosed block."""
    stats: dict[str, float | None] = {"latency_s": None, "peak_gpu_memory_mb": None}
    cuda = False
    try:
        import torch

        cuda = torch.cuda.is_available()
        if cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
    except ImportError:
        torch = None  # type: ignore[assignment]
    t0 = time.perf_counter()
    try:
        yield stats
    finally:
        if cuda:
            torch.cuda.synchronize()
            stats["peak_gpu_memory_mb"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
        stats["latency_s"] = round(time.perf_counter() - t0, 4)
