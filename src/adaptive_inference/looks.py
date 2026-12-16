"""Pre-specified "looks": one greedy inference call with a fixed prompt and input resolution.

A look returns the generated answer, first-step yes/no log-probabilities and
measured cost. Looks are deterministic (greedy decoding), so a policy that uses
only some of the looks can be evaluated offline from records of all looks; its
cost is summed over the looks it would have requested.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

from PIL import Image

from ..models.base import GenerationConfig, VisionLanguageModel
from ..preprocessing.text import canonical_yes_no


@dataclass(frozen=True)
class LookSpec:
    look_id: str
    prompt_template: str
    image_side: int
    image_resize: str = "cap"

    def generation_config(self, max_new_tokens: int = 8,
                          candidates: Iterable[str] = ("yes", "no")) -> GenerationConfig:
        return GenerationConfig(max_new_tokens=max_new_tokens, do_sample=False, return_token_logprobs=True,
                                candidate_answers=list(candidates), prompt_template=self.prompt_template,
                                max_image_side=self.image_side, image_resize=self.image_resize)


def looks_from_config(cfg: dict[str, Any]) -> list[LookSpec]:
    looks = [LookSpec(look_id=l["id"], prompt_template=l["prompt_template"], image_side=int(l["image_side"]),
                      image_resize=l.get("image_resize", "cap")) for l in cfg["looks"]]
    ids = [l.look_id for l in looks]
    if len(set(ids)) != len(ids):
        raise ValueError(f"duplicate look ids: {ids}")
    return looks


def run_look(model: VisionLanguageModel, image: Image.Image, question: str, spec: LookSpec,
             max_new_tokens: int = 8, candidates: Iterable[str] = ("yes", "no")) -> dict[str, Any]:
    res = model.generate(image, question, spec.generation_config(max_new_tokens, candidates))
    out = res.outputs[0]
    lp = out.candidate_logprobs or {}
    return {
        "look_id": spec.look_id,
        "text": out.text,
        "answer": canonical_yes_no(out.text),
        "lp_yes": lp.get("yes"),
        "lp_no": lp.get("no"),
        "sequence_logprob": out.sequence_logprob,
        "prompt_tokens": res.prompt_tokens,
        "generated_tokens": out.n_generated_tokens,
        "latency_s": res.latency_s,
        "total_latency_s": res.total_latency_s,
        "peak_gpu_memory_mb": res.peak_gpu_memory_mb,
        "image_size": list(res.image_size) if res.image_size else None,
    }


def abnormality_logodds(record: dict[str, Any], polarity: str) -> float:
    """z = lp(abnormal answer) - lp(normal answer) at the first generated step."""
    if record.get("lp_yes") is None or record.get("lp_no") is None:
        raise ValueError(f"look {record.get('look_id')} has no candidate log-probabilities")
    d = float(record["lp_yes"]) - float(record["lp_no"])
    if polarity == "yes_is_abnormal":
        return d
    if polarity == "no_is_abnormal":
        return -d
    raise ValueError(f"non-usable polarity {polarity!r}")
