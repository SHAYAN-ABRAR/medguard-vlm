"""Configurable verification operations (Sprint 2, task 3). Each call returns one ``Evidence`` record.

Implemented for the pilot's claim type, ``closed_abnormality``: the model answered a
closed yes/no question with the option that asserts an abnormality.

===================  =========================================================  ==================
operation            what it does                                               evidence_type
===================  =========================================================  ==================
vlm_look             the VLM on the original image at one resolution            vlm_logodds
                     (original inference; resolution rechecks)
vlm_look + crop      the same question on a crop around a region                vlm_logodds
vlm_look + mask      the same question with the region blacked out              vlm_logodds
                     (a persistence check in the spirit of CoEV)
semantic_entropy     N sampled answers clustered by polarity                    semantic_entropy
encoder_similarity   an independent image-text encoder (``encoders.py``)        encoder_similarity
===================  =========================================================  ==================

Scores: higher = more support for the claimed abnormality. Different evidence types
are on different scales and none is a calibrated probability.

Regions come from the evaluated VLM itself (``propose_region``), so crop and mask
evidence is not independent of it. Cropping can remove clinically relevant context,
and masked images are unlike training images; neither is assumed to help.
An alternative VLM is ``vlm_look`` with another model object.
"""

from __future__ import annotations

import dataclasses
import json
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from PIL import Image, ImageDraw

from ..adaptive_inference.looks import LookSpec, abnormality_logodds
from ..claim_extraction.abnormality_polarity import Polarity
from ..models.base import GenerationConfig, GenerationResult, VisionLanguageModel
from ..preprocessing.text import canonical_yes_no
from ..uncertainty.semantic_entropy import (
    claim_agreement, cluster_closed_answers, discrete_semantic_entropy, entropy_at_budgets,
)

CLAIM_TYPE = "closed_abnormality"
Box = tuple[float, float, float, float]          # x1, y1, x2, y2 in original-image pixels
Transform = Callable[[Image.Image], Image.Image | None]


@dataclass
class Evidence:
    operation: str
    evidence_type: str
    model_id: str
    score: float | None
    status: str = "ok"                           # ok | failed | not_applicable
    calls: int = 0
    input_tokens: int = 0                        # text + visual prompt tokens
    visual_tokens: int | None = None
    output_tokens: int = 0
    latency_s: float = 0.0                       # model forward/generate only
    wall_s: float = 0.0                          # end to end, incl. image preprocessing
    peak_gpu_mb: float | None = None
    applicable_claim_types: tuple[str, ...] = (CLAIM_TYPE,)
    detail: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def _costs(res: GenerationResult) -> dict[str, Any]:
    return dict(calls=res.n_inference_calls, input_tokens=res.prompt_tokens, visual_tokens=res.visual_tokens,
                output_tokens=res.generated_tokens, latency_s=res.latency_s, peak_gpu_mb=res.peak_gpu_memory_mb)


def vlm_look(model: VisionLanguageModel, image: Image.Image, question: str, polarity: str, spec: LookSpec,
             op_name: str | None = None, transform: Transform | None = None) -> Evidence:
    """One greedy look; score = log-odds of the abnormal answer (pilot definition)."""
    name, t0 = op_name or spec.look_id, time.perf_counter()
    try:
        img = image if transform is None else transform(image)
        if img is None:
            return Evidence(name, "vlm_logodds", model.name, None, status="not_applicable")
        res = model.generate(img, question, spec.generation_config())
        out = res.outputs[0]
        lp = out.candidate_logprobs or {}
        score = abnormality_logodds({"look_id": name, "lp_yes": lp.get("yes"), "lp_no": lp.get("no")}, polarity)
        return Evidence(name, "vlm_logodds", model.name, score, wall_s=time.perf_counter() - t0,
                        detail={"answer": canonical_yes_no(out.text), "image_size": res.image_size,
                                "lp_yes": lp.get("yes"), "lp_no": lp.get("no")}, **_costs(res))
    except Exception as exc:  # noqa: BLE001 - a failed operation is data, recorded with its status
        return Evidence(name, "vlm_logodds", model.name, None, status="failed", wall_s=time.perf_counter() - t0,
                        detail={"error": f"{type(exc).__name__}: {exc}"[:300]})


def semantic_entropy(model: VisionLanguageModel, image: Image.Image, question: str, polarity: str, spec: LookSpec,
                     n: int = 15, temperature: float = 1.0, seed: int = 0, op_name: str | None = None) -> Evidence:
    """Local approximation of discrete semantic entropy: n samples in one batched call, polarity clusters.

    score = -entropy (higher = more consistent). ``claim_agreement`` in detail is the
    share of samples repeating the claimed abnormal answer (a variant, not published B2).
    """
    name, t0 = op_name or f"semantic_entropy@T{temperature:g}", time.perf_counter()
    try:
        cfg = dataclasses.replace(spec.generation_config(), do_sample=True, temperature=temperature,
                                  num_return_sequences=n, seed=seed, candidate_answers=None,
                                  return_token_logprobs=False)
        res = model.generate(image, question, cfg)
        ids = cluster_closed_answers([o.text for o in res.outputs])
        abnormal = Polarity(polarity).abnormal_answer
        budgets = [k for k in (2, 3, 5, 10, 15) if k <= n]
        detail = {"clusters": ids, "n_unparsed": sum(c == "unparsed" for c in ids),
                  "claim_agreement": claim_agreement(ids, abnormal),
                  "entropy_by_budget": entropy_at_budgets(ids, budgets),
                  "agreement_by_budget": {k: claim_agreement(ids[:k], abnormal) for k in budgets},
                  "temperature": temperature, "n_samples": n}
        return Evidence(name, "semantic_entropy", model.name, -discrete_semantic_entropy(ids),
                        wall_s=time.perf_counter() - t0, detail=detail, **_costs(res))
    except Exception as exc:  # noqa: BLE001
        return Evidence(name, "semantic_entropy", model.name, None, status="failed", wall_s=time.perf_counter() - t0,
                        detail={"error": f"{type(exc).__name__}: {exc}"[:300]})


REGION_PROMPT = ("Locate the part of the image that is most relevant to this question: {question}\n"
                 "Answer only with JSON in the form {{\"bbox_2d\": [x1, y1, x2, y2]}}.")


def parse_box(text: str, size: tuple[int, int], scale: float = 1000.0) -> Box | None:
    """First four numbers after "bbox_2d" (or anywhere), read as coordinates on a 0..scale grid."""
    m = re.search(r"bbox_2d\W*\[([^\]]+)\]", text) or re.search(r"\[([^\]]+)\]", text)
    nums = [float(v) for v in re.findall(r"-?\d+(?:\.\d+)?", m.group(1))] if m else []
    if len(nums) < 4:
        return None
    w, h = size
    x1, y1, x2, y2 = (min(max(v / scale, 0.0), 1.0) for v in nums[:4])
    if x2 <= x1 or y2 <= y1:
        return None
    return x1 * w, y1 * h, x2 * w, y2 * h


def propose_region(model: VisionLanguageModel, image: Image.Image, question: str, side: int = 768,
                   scale: float = 1000.0) -> tuple[Box | None, Evidence]:
    """Ask the VLM where the question's evidence is. Not independent of the VLM being checked."""
    t0 = time.perf_counter()
    cfg = GenerationConfig(max_new_tokens=48, do_sample=False, return_token_logprobs=False,
                           prompt_template=REGION_PROMPT, max_image_side=side, image_resize="cap")
    try:
        res = model.generate(image, question, cfg)
        box = parse_box(res.outputs[0].text, image.size, scale)
        ev = Evidence("propose_region", "region", model.name, None, status="ok" if box else "failed",
                      wall_s=time.perf_counter() - t0, detail={"box": box, "raw": res.outputs[0].text[:120]},
                      **_costs(res))
        return box, ev
    except Exception as exc:  # noqa: BLE001
        return None, Evidence("propose_region", "region", model.name, None, status="failed",
                              wall_s=time.perf_counter() - t0, detail={"error": f"{type(exc).__name__}: {exc}"[:300]})


def crop(box: Box | None, margin: float = 0.15) -> Transform:
    """Crop to the box enlarged by ``margin`` of its size on each side (None: not applicable)."""
    def apply(img: Image.Image) -> Image.Image | None:
        if box is None:
            return None
        x1, y1, x2, y2 = box
        dx, dy = (x2 - x1) * margin, (y2 - y1) * margin
        return img.crop((max(0, round(x1 - dx)), max(0, round(y1 - dy)),
                         min(img.width, round(x2 + dx)), min(img.height, round(y2 + dy))))
    return apply


def mask(box: Box | None, fill: tuple[int, int, int] = (0, 0, 0)) -> Transform:
    """Black out the box (None: not applicable)."""
    def apply(img: Image.Image) -> Image.Image | None:
        if box is None:
            return None
        out = img.copy()
        ImageDraw.Draw(out).rectangle([round(v) for v in box], fill=fill)
        return out
    return apply


def evidence_line(item_id: str, evidence: list[Evidence]) -> str:
    """One JSON line per claim (sample-level; written only under git-ignored experiments/runs/)."""
    return json.dumps({"item_id": item_id, "evidence": [e.to_dict() for e in evidence]}, ensure_ascii=False)
