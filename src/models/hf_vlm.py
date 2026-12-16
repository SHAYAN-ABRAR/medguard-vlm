"""Hugging Face transformers backend for image-text-to-text models.

Local inference only (no data leaves the machine). Supports bf16, 8-bit and
4-bit (bitsandbytes NF4) loading, deterministic greedy decoding, seeded
sampling, raw-logit token log-probabilities, first-step candidate-answer
log-probabilities and pooled hidden states.
"""

from __future__ import annotations

import gc
import math
import time
from typing import Any

from PIL import Image

from .base import (GenerationConfig, GenerationOutput, GenerationResult, VisionLanguageModel, measure_cost,
                   prepare_image)


class HFVisionLanguageModel(VisionLanguageModel):
    capabilities = {"token_logprobs": True, "hidden_states": True, "candidate_logprobs": True}

    def __init__(self, repo_id: str, revision: str | None = None, name: str | None = None,
                 precision: str = "bf16", device_map: str = "cuda", local_files_only: bool = False,
                 attn_implementation: str = "sdpa") -> None:
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.name = name or repo_id
        self.repo_id = repo_id
        self.revision = revision
        self.precision = precision
        quant = None
        if precision in {"int8", "nf4"}:
            from transformers import BitsAndBytesConfig

            quant = (BitsAndBytesConfig(load_in_8bit=True) if precision == "int8" else
                     BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                        bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True))
        self.processor = AutoProcessor.from_pretrained(repo_id, revision=revision, local_files_only=local_files_only)
        # use_kernels=False: never download/execute precompiled "hub kernels" at load time
        # (third-party binaries; also breaks offline runs). Standard PyTorch SDPA is used.
        kwargs: dict[str, Any] = dict(revision=revision, device_map=device_map, local_files_only=local_files_only,
                                      attn_implementation=attn_implementation, dtype=torch.bfloat16,
                                      use_kernels=False)
        if quant is not None:
            kwargs["quantization_config"] = quant
        self.model = AutoModelForImageTextToText.from_pretrained(repo_id, **kwargs)
        self.model.eval()
        self.tokenizer = getattr(self.processor, "tokenizer", self.processor)
        self._candidate_cache: dict[str, list[int]] = {}

    # ------------------------------------------------------------------
    def _messages(self, image: Image.Image | None, question: str, config: GenerationConfig) -> list[dict]:
        content: list[dict[str, Any]] = []
        if image is not None:
            content.append({"type": "image", "image": image})
        content.append({"type": "text", "text": config.prompt_template.format(question=question)})
        messages = []
        if config.system_prompt:
            messages.append({"role": "system", "content": [{"type": "text", "text": config.system_prompt}]})
        messages.append({"role": "user", "content": content})
        return messages

    def _candidate_token_ids(self, word: str) -> list[int]:
        """First-token ids of common surface forms of a candidate answer."""
        if word not in self._candidate_cache:
            ids = set()
            for form in {word, word.capitalize(), word.upper(), " " + word, " " + word.capitalize()}:
                toks = self.tokenizer.encode(form, add_special_tokens=False)
                if toks:
                    ids.add(toks[0])
            self._candidate_cache[word] = sorted(ids)
        return self._candidate_cache[word]

    def generate(self, image: Image.Image | None, question: str, config: GenerationConfig) -> GenerationResult:
        import torch

        t_start = time.perf_counter()
        if image is not None:
            image = prepare_image(image, config.max_image_side, config.image_resize)
        inputs = self.processor.apply_chat_template(
            self._messages(image, question, config), add_generation_prompt=True, tokenize=True,
            return_dict=True, return_tensors="pt").to(self.model.device)
        prompt_len = int(inputs["input_ids"].shape[1])
        image_token_id = getattr(self.processor, "image_token_id", None)
        visual_tokens = (int((inputs["input_ids"] == image_token_id).sum()) if image is not None
                         and image_token_id is not None else None)
        gen_kwargs: dict[str, Any] = dict(
            max_new_tokens=config.max_new_tokens, do_sample=config.do_sample,
            num_return_sequences=config.num_return_sequences, return_dict_in_generate=True,
            output_logits=config.return_token_logprobs or bool(config.candidate_answers),
            output_hidden_states=config.return_hidden_states,
        )
        if config.do_sample:
            gen_kwargs.update(temperature=config.temperature, top_p=config.top_p,
                              top_k=config.top_k if config.top_k is not None else 0)
        else:
            gen_kwargs.update(temperature=None, top_p=None, top_k=None)
        if config.seed is not None:
            torch.manual_seed(config.seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(config.seed)
        with torch.inference_mode(), measure_cost() as cost:
            out = self.model.generate(**inputs, **gen_kwargs)
        seqs = out.sequences[:, prompt_len:]
        eos_ids = self._eos_ids()
        outputs = []
        for b in range(seqs.shape[0]):
            ids = seqs[b].tolist()
            n = len(ids)
            for i, t in enumerate(ids):
                if t in eos_ids:
                    n = i + 1  # include EOS as a generated token for cost accounting
                    break
            text = self.tokenizer.decode(ids[:n], skip_special_tokens=True).strip()
            o = GenerationOutput(text=text, n_generated_tokens=n)
            if config.return_token_logprobs and getattr(out, "logits", None):
                lps = []
                for step in range(n):
                    logp = torch.log_softmax(out.logits[step][b].float(), dim=-1)
                    lps.append(float(logp[ids[step]]))
                content = [lp for lp, t in zip(lps, ids[:n]) if t not in eos_ids] or lps
                o.token_logprobs = lps
                o.sequence_logprob = float(sum(content))
                o.mean_token_logprob = float(sum(content) / len(content)) if content else None
                o.min_token_logprob = float(min(content)) if content else None
            if config.candidate_answers and getattr(out, "logits", None):
                logp0 = torch.log_softmax(out.logits[0][b].float(), dim=-1)
                o.candidate_logprobs = {
                    c: float(torch.logsumexp(logp0[self._candidate_token_ids(c)], dim=0))
                    for c in config.candidate_answers
                }
            if config.return_hidden_states and getattr(out, "hidden_states", None):
                states = [out.hidden_states[step][-1][b, -1, :].float() for step in range(min(n, len(out.hidden_states)))]
                if states:
                    o.hidden_state = torch.stack(states).mean(0).cpu().tolist()
            outputs.append(o)
        return GenerationResult(outputs=outputs, model_name=self.name, model_revision=self.revision,
                                prompt_tokens=prompt_len, latency_s=cost["latency_s"] or 0.0,
                                peak_gpu_memory_mb=cost["peak_gpu_memory_mb"], n_inference_calls=1,
                                config=config.to_dict(),
                                total_latency_s=round(time.perf_counter() - t_start, 4),
                                image_size=tuple(image.size) if image is not None else None,
                                visual_tokens=visual_tokens)

    def _eos_ids(self) -> set[int]:
        ids = set()
        gen_eos = getattr(self.model.generation_config, "eos_token_id", None)
        for v in (gen_eos if isinstance(gen_eos, list) else [gen_eos]):
            if v is not None:
                ids.add(int(v))
        if getattr(self.tokenizer, "eos_token_id", None) is not None:
            ids.add(int(self.tokenizer.eos_token_id))
        if getattr(self.tokenizer, "pad_token_id", None) is not None:
            ids.add(int(self.tokenizer.pad_token_id))
        return ids

    def unload(self) -> None:
        import torch

        del self.model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def logprob_to_prob(lp: float | None) -> float | None:
    return None if lp is None else math.exp(lp)
