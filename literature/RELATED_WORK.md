# Related work: verification notes

Status 2026-12-16. Each entry says what was checked, where it was checked, and what remains unverified. "Verified" means the bibliographic facts were read on the primary page listed. It does not mean the method was reproduced: no published method has been reproduced in this repository (see `configs/baselines/b5_published_methods.yaml`).

## 1. Directly competing methods (baseline B5)

### ReXTrust (white-box, report-level findings)

- **Citation.** Hardy R, Kim SE, Ro DH, Rajpurkar P. *ReXTrust: A Model for Fine-Grained Hallucination Detection in AI-Generated Radiology Reports.* Proceedings of The First AAAI Bridge Program on AI for Medicine and Healthcare, PMLR 281:173–182, 2025. arXiv:2412.15264.
- **Checked on:** https://proceedings.mlr.press/v281/hardy25a.html (title, authors, volume, pages, editors).
- **Method.**
  - A self-attention module is trained on the hidden states of the large vision-language model that writes the report, and outputs a hallucination-risk score for each finding.
  - Evaluated on a subset of MIMIC-CXR; the abstract reports AUROC 0.8751 over all findings and 0.8963 on clinically significant findings.
- **Code:** none linked on the PMLR page, and none found by web search.
- **For this project:** needs MIMIC-CXR (credentialed; blocked here), finding-level labels and white-box access to a report generator. It cannot be reproduced now. An attention-based approximation would have to be called "ReXTrust-inspired".

### CoEV: Counter-Evidence Verification (black-box, plus image masking)

- **Citation.** Zhou N, Zou K, Liu M, He L, Zhu J, Zhang Y, Chen H, Fu H. *Hallucination Detection and Correction in Medical VLMs via Counter-Evidence Verification.* arXiv:2606.18609 v1, 17 Jun 2026. arXiv comment: "MICCAI 2026 Accept. Submission Version". The camera-ready version was not checked.
- **Checked on:**
  - https://arxiv.org/abs/2606.18609 and its HTML full text;
  - https://github.com/Zhounan1222/CoEV.
- **Method.**
  - The method is training-free. It extracts each positive claim, masks the image region for that claim, re-runs the same VLM, and checks whether the claim persists (a "grounding" signal).
  - That signal is combined with factual correctness into four quadrants, and flagged statements are corrected.
  - Evaluated on VQA-RAD and MIMIC-VQA (VQA) and on MIMIC-CXR and IU-Xray (reports), with hallucination labels from the GREEN model.
- **Unspecified in the paper:**
  - the region localizer (written only as "a radiology expert" 𝒢);
  - the persistence check;
  - how the continuous score behind PR-AUC/ROC-AUC is computed.
- **Internal inconsistencies:**
  - the abstract reports a 3.9-point ROC-AUC gain where the text says 3.1;
  - InternVL appears as 2B in one table and 8B in others.
- **Code.** The repository holds only a one-line README (1 commit, 15 Jun 2026) and no licence; the abstract says "Code will be released upon acceptance".
- **For this project:**
  - Not reproducible now.
  - **It is the closest published work to the "more informative looks" direction** (re-asking on a modified image). A cropping or masking re-look developed here must be compared with it before any novelty is claimed.
  - CoEV also reports on VQA-RAD; which split it used is not stated.

### Discrete semantic entropy for radiology VLMs (black-box; this project's B2)

- **Citation.** Wienholt P, Caselitz S, Siepmann R, Bruners P, Bressem K, Kuhl C, Kather JN, Nebelung S, Truhn D. *Hallucination filtering in radiology vision-language models using discrete semantic entropy.* Eur Radiol 2026. doi:10.1007/s00330-026-12384-z. Preprint arXiv:2510.09256 (v1 10 Oct 2025, v2 25 Feb 2026; CC BY 4.0).
- **Checked on:**
  - https://arxiv.org/abs/2510.09256 and its HTML full text, including the journal reference "Eur Radiol (2026)";
  - https://github.com/TruhnLab/VisionSemanticEntropy.
- **Springer page:** it needs a login, so the journal's volume, issue and pages were not re-checked this session. `docs/PILOT_PROTOCOL.md` cites 36(7):6107–6118 from an earlier check.
- **Method.**
  - **Models and sampling.** GPT-4o and GPT-4.1 through the Azure API, with 15 answers per question at temperature 1.0 and a baseline answer at temperature 0.1.
  - **Clustering.** Answers are grouped by mutual entailment, judged by the same GPT model. Entropy uses log base 10.
  - **Thresholds.** 0.3 and 0.6, which are 1/4 and 1/2 of log10(15).
  - **Data.** VQA-Med 2019 test (500 pairs) and RadDataset (206 images).
  - **Headline result.** Accuracy rose from 51.7% to 76.3% on the 334 of 706 questions kept by GPT-4o at a threshold of 0.3.
- **Code.** The repository has no licence file, so it is not reused here, and it calls hosted OpenAI or Azure APIs.
- **For this project:** B2 (`src/uncertainty/semantic_entropy.py`) is a local-model adaptation. Thresholds are not transferred: comparisons are made at matched coverage.

### MedVH (benchmark, not a detector)

- **Citations.**
  - Gu Z, Chen J, Liu F, Yin C, Zhang P. *MedVH: Toward Systematic Evaluation of Hallucination for Large Vision Language Models in the Medical Context.* Advanced Intelligent Systems 2026;8(1):2500255. doi:10.1002/aisy.202500255.
  - Data on PhysioNet, v1.0.1, doi:10.13026/0qtp-3d10.
- **Checked on:** PhysioNet and Crossref (earlier session; see `configs/datasets/medvh.yaml`). The author list differs between the PhysioNet page and Crossref.
- **URL mix-up.** The master prompt listed the PMLR "hardy25a" URL next to MedVH, but that URL is the ReXTrust paper.
- **For this project:** a credentialed benchmark, `BLOCKED_PENDING_AUTHORIZATION`.

## 2. Method foundations used by the pilot or B2

- **Semantic entropy (verified):** Farquhar S, Kossen J, Kuhn L, Gal Y. *Detecting hallucinations in large language models using semantic entropy.* Nature 2024;630(8017):625–630. doi:10.1038/s41586-024-07421-0. Checked against Crossref and PubMed Central (PMC11186750) via web search.
- **Not re-verified this session:**
  - Kuhn L, Gal Y, Farquhar S. *Semantic uncertainty: linguistic invariances for uncertainty estimation in natural language generation.* ICLR 2023.
  - The pilot protocol's method references: Platt (1999), Geifman & El-Yaniv (NeurIPS 2017), Guo et al. (ICML 2017).

## 3. Seen in search results only (not read; check before citing)

| Work | Identifier as seen | Why it may matter |
|---|---|---|
| RadFlag: a black-box hallucination detection method for medical VLMs | arXiv:2411.00299 | Sampling-based black-box detector; CoEV and ReXTrust compare against it; code reportedly at github.com/rajpurkarlab/RadFlag |
| UniVRSE: vision-conditioned semantic entropy for medical VLMs | arXiv:2503.20504 | Claim-level semantic entropy conditioned on the image; close to B2 and to claim-level use |
| Med-HallMark / MediHallDetector | arXiv:2406.10185 | Hallucination benchmark and detector |
| Med-VCD: visual contrastive decoding | arXiv:2512.01922 | Mitigation, not detection |
| Process reward models for sentence-level verification of radiology reports | arXiv:2510.23217 | Re-implements ReXTrust as a baseline (MAIRA-2 embeddings) |
| Med-StepBench | arXiv:2605.10002 | Hallucination benchmark (2D and 3D) |

## 4. Where the pilot sits (no novelty claimed)

The pilot asks a narrow question. Given a VLM's yes/no abnormality claims, does spending a second and third look only on uncertain claims beat a fixed second look on every claim? The comparison holds the share of claims kept and the number of model calls fixed.

Among the published works above:
- None reports that comparison under matched coverage and matched budget.
- CoEV re-queries every claim on a modified image.
- Wienholt et al. sample 15 times per question.
- ReXTrust needs training and internal access.

That gap is not evidence that the idea is new. The pilot found no difference (`docs/pilot/PILOT_RESULTS.md`). A systematic search, including RadFlag, UniVRSE and work on adaptive or budgeted test-time compute in VLMs, is required before any novelty statement.
