"""PMC-VQA inventory from its question tables (aggregate output only).

* Structure: questions, images and PMC articles per split. The article ID is the
  Figure_path prefix before the first underscore.
* Leakage: articles shared between official splits (the authors guarantee only
  image-disjoint splits).
* Format: answer-letter distribution; yes/no questions (both "yes" and "no" among the choices).
* Modality: a HEURISTIC inventory from keywords in the question and choices (v1) and in
  captions (v2). PMC-VQA has no modality metadata, so this is not reliable metadata.

Usage: python scripts/pmc_vqa_inventory.py [--out docs/sprint2/pmc_vqa_inventory.json]
"""

from __future__ import annotations

import _bootstrap  # noqa: F401

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path("data/raw/public/pmc_vqa")
MODALITY = {  # first match wins; order matters (specific before general)
    "chest_xray": r"chest (?:x-?ray|radiograph|film)|\bcxr\b|posteroanterior|\bpa (?:view|chest)",
    "ct": r"\bct\b|computed tomograph|\bcta\b",
    "mri": r"\bmri?\b|magnetic resonance|t1-weighted|t2-weighted|\bflair\b|diffusion-weighted",
    "xray_other": r"x-?ray|radiograph",
    "ultrasound": r"ultrasound|sonograph|echocardiogra|doppler",
    "pet_nuclear": r"\bpet\b|scintigra|spect|nuclear",
    "angiography": r"angiogra",
    "microscopy_pathology": r"histolog|microscop|staining|\bh&e\b|immunohisto|biopsy|cells?\b",
    "endoscopy_photo": r"endoscop|fundus|photograph|dermoscop|oct\b",
}


def article(path: str) -> str:
    return Path(path).name.split("_")[0]


def modality(text: str) -> str:
    t = text.lower()
    return next((m for m, rx in MODALITY.items() if re.search(rx, t)), "unknown")


def summarize(df: pd.DataFrame, text_cols: list[str], answer_col: str) -> dict:
    choices = [c for c in df.columns if c.startswith("Choice")]
    ch = df[choices].astype(str).apply(lambda s: s.str.strip().str.lower().str.replace(r"^[a-d]\s*[:.]\s*", "", regex=True).str.strip())
    yes_no = ch.apply(lambda r: {"yes", "no"} <= set(r), axis=1)
    text = df[text_cols].astype(str).agg(" ".join, axis=1)
    return {"questions": int(len(df)), "images": int(df["Figure_path"].nunique()),
            "articles": int(df["Figure_path"].map(article).nunique()),
            "answer_letters": dict(Counter(df[answer_col].astype(str).str.strip().str[:1])),
            "yes_no_questions": int(yes_no.sum()),
            "modality_heuristic": dict(Counter(text.map(modality)).most_common())}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="docs/sprint2/pmc_vqa_inventory.json")
    args = ap.parse_args(argv)
    out: dict = {"note": "aggregate counts; modality is keyword-based (heuristic), not dataset metadata"}
    v1 = {s: pd.read_csv(ROOT / f"{s}.csv") for s in ("train", "test", "test_clean")}
    for s, df in v1.items():
        out[f"v1_{s}"] = summarize(df, ["Question"] + [c for c in df.columns if c.startswith("Choice")], "Answer_label")
    v2 = {s: pd.read_csv(ROOT / f"{s}_2.csv") for s in ("train", "test")}
    for s, df in v2.items():
        out[f"v2_{s}"] = summarize(df, ["Question", "Caption"], "Answer")
    arts = {k: set(df["Figure_path"].map(article)) for k, df in {**{f"v1_{s}": d for s, d in v1.items()},
                                                                 **{f"v2_{s}": d for s, d in v2.items()}}.items()}
    imgs = {k: set(df["Figure_path"].map(lambda p: Path(p).name)) for k, df in v1.items()}
    out["leakage"] = {
        "v1_train_test_shared_articles": len(arts["v1_train"] & arts["v1_test"]),
        "v1_train_test_clean_shared_articles": len(arts["v1_train"] & arts["v1_test_clean"]),
        "v1_train_test_shared_images": len(imgs["train"] & imgs["test"]),
        "v2_train_test_shared_articles": len(arts["v2_train"] & arts["v2_test"]),
        "v1_test_clean_articles_in_v2_train": len(arts["v1_test_clean"] & arts["v2_train"]),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
