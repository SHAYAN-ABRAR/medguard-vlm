"""Deterministic mock VLM for unit tests and dry runs (no weights, no GPU).

Answers are a pure function of (question, seed, sequence index), so tests are
reproducible. It is NOT a model of anything and must never produce results
reported as experimental findings.
"""

from __future__ import annotations

import hashlib
import math

from PIL import Image

from .base import GenerationConfig, GenerationOutput, GenerationResult, VisionLanguageModel


def _u(*parts) -> float:
    h = hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()
    return int(h[:12], 16) / 16**12


class MockVLM(VisionLanguageModel):
    name = "mock-vlm"
    revision = "mock"
    capabilities = {"token_logprobs": True, "hidden_states": True, "candidate_logprobs": True}

    def __init__(self, p_yes: float = 0.5, noise: float = 0.3, latency_s: float = 0.0,
                 look_noise: float = 0.2) -> None:
        self.p_yes = p_yes
        self.noise = noise
        self.look_noise = look_noise   # deterministic per-(prompt, image size) perturbation
        self.latency_s = latency_s
        self.calls = 0

    def generate(self, image: Image.Image | None, question: str, config: GenerationConfig) -> GenerationResult:
        self.calls += 1
        base = _u("q", question)                     # question-specific preference
        if self.look_noise:
            jitter = _u("look", question, config.prompt_template, config.max_image_side, config.image_resize) - 0.5
            base = min(max(base + self.look_noise * jitter, 0.001), 0.999)
        outs = []
        for k in range(config.num_return_sequences):
            if config.do_sample:
                draw = _u("s", question, config.seed, k)
                p = min(max(base + self.noise * (draw - 0.5), 0.0), 1.0)
            else:
                p = base
            ans = "yes" if p >= 1 - self.p_yes else "no"
            conf = 0.5 + abs(base - 0.5)
            lp = math.log(conf)
            outs.append(GenerationOutput(
                text=ans, n_generated_tokens=2, token_logprobs=[lp, 0.0], sequence_logprob=lp,
                mean_token_logprob=lp / 2, min_token_logprob=lp,
                candidate_logprobs={"yes": math.log(max(base, 1e-6)), "no": math.log(max(1 - base, 1e-6))}
                if config.candidate_answers else None,
                hidden_state=[base, 1 - base] if config.return_hidden_states else None))
        return GenerationResult(outputs=outs, model_name=self.name, model_revision=self.revision,
                                prompt_tokens=len(question.split()) + 64, latency_s=self.latency_s,
                                peak_gpu_memory_mb=None, n_inference_calls=1, config=config.to_dict(),
                                total_latency_s=self.latency_s,
                                image_size=tuple(image.size) if image is not None else None)
