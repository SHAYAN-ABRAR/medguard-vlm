"""Independent image-text encoder evidence (Sprint 3): BiomedCLIP through open_clip.

The score is a cosine-similarity MARGIN between a text asserting the claimed abnormality
and a matched text denying it (higher = more support for the claim). It is not a
calibrated probability of disease, and BiomedCLIP is not a validated diagnostic classifier.
Prompts come from metadata and the polarity rule's matched term through the fixed templates
in configs/sprint3/biomedclip_prompts.yaml (not clinically reviewed).
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from ..claim_extraction.claims import QuestionItem
from ..models.base import measure_cost
from .operations import Evidence

VISUAL_TOKENS = 196  # ViT-B/16 at 224 px: 14 x 14 patches


def context_phrase(item: QuestionItem, cfg: dict[str, Any]) -> str:
    mod = cfg["context"]["modality"].get(item.modality or "", cfg["context"]["modality"]["default"])
    region = cfg["context"]["region"].get((item.organ or "").strip())
    return f"{mod} of the {region}" if region else mod


def finding_phrase(item: QuestionItem, cfg: dict[str, Any]) -> str:
    term = (item.polarity_matched or "").strip().lower()
    if item.polarity != "yes_is_abnormal" or not term or term in cfg["generic_terms"]:
        return cfg["generic_finding"]
    return cfg["term_map"].get(term, term)


def prompt_pairs(item: QuestionItem, cfg: dict[str, Any]) -> tuple[dict[str, tuple[str, str]], dict[str, tuple[str, str]]]:
    """(family -> (pos, neg), synonym -> (pos, neg)) for one question."""
    ctx, finding = context_phrase(item, cfg), finding_phrase(item, cfg)

    def pair(template: dict[str, str], f: str) -> tuple[str, str]:
        return template["pos"].format(context=ctx, finding=f), template["neg"].format(context=ctx, finding=f)

    families = {name: pair(t, finding) for name, t in cfg["families"].items()}
    syn_t = cfg["families"][cfg["synonym_family"]]
    synonyms = {s: pair(syn_t, s) for s in cfg["synonyms"].get(finding, [])}
    return families, synonyms


class BiomedCLIP:
    """BiomedCLIP in fp32 on one device; refuses to run unless the cache holds the pinned revision."""

    def __init__(self, repo: str, revision: str, device: str = "cuda") -> None:
        import open_clip
        from huggingface_hub import constants

        ref = Path(constants.HF_HUB_CACHE) / f"models--{repo.replace('/', '--')}" / "refs" / "main"
        if not ref.exists() or ref.read_text(encoding="utf-8").strip() != revision:
            raise RuntimeError(f"cached {repo} is not at the pinned revision {revision}")
        self.name, self.revision, self.device = repo, revision, device
        self.model, self.preprocess = open_clip.create_model_from_pretrained(f"hf-hub:{repo}")
        self.model = self.model.to(device).eval()
        self.tokenizer = open_clip.get_tokenizer(f"hf-hub:{repo}")
        self._text: dict[str, Any] = {}

    def similarities(self, image: Image.Image, texts: list[str]) -> tuple[np.ndarray, int]:
        """Cosine similarity of the image with each text, and how many texts were newly encoded."""
        import torch

        new = [t for t in dict.fromkeys(texts) if t not in self._text]
        with torch.inference_mode():
            if new:
                emb = self.model.encode_text(self.tokenizer(new, context_length=256).to(self.device), normalize=True)
                self._text.update(zip(new, emb.float().cpu()))
            img = self.model.encode_image(self.preprocess(image).unsqueeze(0).to(self.device), normalize=True)
        return (img.float().cpu() @ torch.stack([self._text[t] for t in texts]).T)[0].numpy(), len(new)


def encoder_check(enc: BiomedCLIP, image: Image.Image, families: dict[str, tuple[str, str]],
                  synonyms: dict[str, tuple[str, str]]) -> Evidence:
    """score = mean margin over prompt families; per-family and per-synonym pos/neg/margin in detail."""
    t0, model_id = time.perf_counter(), f"{enc.name}@{enc.revision[:8]}"
    try:
        pairs = {**{f"family:{k}": v for k, v in families.items()}, **{f"synonym:{k}": v for k, v in synonyms.items()}}
        with measure_cost() as cost:
            sims, n_new = enc.similarities(image, [t for pos_neg in pairs.values() for t in pos_neg])
        out = {k: {"pos": float(sims[2 * i]), "neg": float(sims[2 * i + 1]), "margin": float(sims[2 * i] - sims[2 * i + 1])}
               for i, k in enumerate(pairs)}
        score = float(np.mean([v["margin"] for k, v in out.items() if k.startswith("family:")]))
        return Evidence("biomedclip", "encoder_similarity", model_id, score, calls=1, visual_tokens=VISUAL_TOKENS,
                        latency_s=cost["latency_s"] or 0.0, wall_s=time.perf_counter() - t0,
                        peak_gpu_mb=cost["peak_gpu_memory_mb"],
                        detail={"pairs": out, "texts": pairs, "n_texts_encoded": n_new})
    except Exception as exc:  # noqa: BLE001 - a failed operation is data, recorded with its status
        return Evidence("biomedclip", "encoder_similarity", model_id, None, status="failed",
                        wall_s=time.perf_counter() - t0, detail={"error": f"{type(exc).__name__}: {exc}"[:300]})
