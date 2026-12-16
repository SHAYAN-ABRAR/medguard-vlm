# Dataset access report

Generated 2026-12-16T04:24:44+00:00 by `scripts/check_dataset_access.py` (live endpoint probes).
Credentials are reported by presence only. PhysioNet CLI credentials: none.

| Dataset | Group | Access category | Access status | Version | License | Size (GB) | Local | Role |
|---|---|---|---|---|---|---|---|---|
| PMC-VQA | A | public_open | **LOCAL_AVAILABLE** | version-1 (227k QA / 149k images) + version-2 (non-compound ... | CC BY-SA (version not stated by the authors) | 0.05 | yes | - |
| SLAKE (English + Chinese medical VQA) | A | public_open | **LOCAL_AVAILABLE** | SLAKE 1.0 (official page dated 2021-01-31; authors note a la... | CC BY 4.0 (declared on the authors' Hugging Face dataset card) | 0.22 | yes | pipeline_test_only |
| VQA-RAD | A | public_open | **LOCAL_AVAILABLE** | OSF project 89kps; data files dated 2018-06-13, Readme 2018-... | CC0 1.0 Universal | 0.02 | yes | - |
| Chest ImaGenome v1.0.0 | B | credentialed | **BLOCKED_PENDING_AUTHORIZATION** | 1.0.0 (PhysioNet, published 2021-07-13; DOI 10.13026/wv01-y2... | PhysioNet Credentialed Health Data License 1.5.0 (+ DUA) | 6.44 | no | - |
| MedVH v1.0.1 (hallucination benchmark) | B | credentialed | **BLOCKED_PENDING_AUTHORIZATION** | 1.0.1 (PhysioNet, published 2025-12-10; DOI 10.13026/0qtp-3d... | PhysioNet Credentialed Health Data License 1.5.0 (+ project DUA) | 1.48 | no | - |
| MIMIC-CXR-JPG v2.1.0 | B | credentialed | **BLOCKED_PENDING_AUTHORIZATION** | 2.1.0 (PhysioNet, published 2024-03-12; DOI 10.13026/jsn5-t9... | PhysioNet Credentialed Health Data License 1.5.0 (+ DUA 1.5.0) | 612.35 | no | - |
| ReXVal v1.0.0 (radiologist error annotations) | B | credentialed | **BLOCKED_PENDING_AUTHORIZATION** | 1.0.0 (PhysioNet, published 2023-06-20; DOI 10.13026/2fp8-qr... | PhysioNet Credentialed Health Data License 1.5.0 (+ DUA) | 0.00 | no | - |
| VinDr-CXR v1.0.0 | B | credentialed | **BLOCKED_PENDING_AUTHORIZATION** | 1.0.0 (PhysioNet, published 2021-06-22; DOI 10.13026/3akn-b2... | PhysioNet Credentialed Health Data License 1.5.0 (+ DUA) | 205.97 | no | - |

## Details and required actions

### PMC-VQA (`pmc_vqa`)

- Access status: **LOCAL_AVAILABLE** (HTTP None). PARTIAL download: 3 file(s) present; not downloaded: train_2.csv, test_2.csv, images.zip, images_2.zip (see _download_manifest.json)
- Requirements: none beyond license
- License: CC BY-SA (version not stated by the authors) (verified from https://huggingface.co/datasets/RadGenome/PMC-VQA (README))
- Official splits: True; patient identifiers available: False
- Citation DOI: None (verification: agent_primary_source (citation requested in the GitHub README); journal venue unverified)

### SLAKE (English + Chinese medical VQA) (`slake`)

- Access status: **LOCAL_AVAILABLE** (HTTP None). Downloaded; see _download_manifest.json
- Requirements: none beyond license
- License: CC BY 4.0 (declared on the authors' Hugging Face dataset card) (verified from https://huggingface.co/api/datasets/BoKelvin/SLAKE)
- Official splits: True; patient identifiers available: False
- Citation DOI: 10.1109/ISBI48211.2021.9434010 (verification: agent_primary_source (Crossref + arXiv))

### VQA-RAD (`vqa_rad`)

- Access status: **LOCAL_AVAILABLE** (HTTP None). Downloaded; see _download_manifest.json
- Requirements: none beyond license
- License: CC0 1.0 Universal (verified from https://api.osf.io/v2/nodes/89kps/?embed=license)
- Official splits: True; patient identifiers available: False
- Citation DOI: 10.1038/sdata.2018.251 (verification: agent_primary_source (Sci Data article page + Crossref, 2026-12-14 research review))

### Chest ImaGenome v1.0.0 (`chest_imagenome`)

- Access status: **BLOCKED_PENDING_AUTHORIZATION** (HTTP 403). no PhysioNet credentials configured locally
- Requirements: credentialed PhysioNet user; training: CITI "Data or Specimens Only Research"; signed DUA
- License: PhysioNet Credentialed Health Data License 1.5.0 (+ DUA) (verified from https://physionet.org/content/chest-imagenome/1.0.0/)
- Official splits: True; patient identifiers available: True
- Citation DOI: 10.13026/wv01-y230 (verification: agent_primary_source)
- Action: Researcher: complete PhysioNet credentialing, the required CITI training and the project DUA, then configure credentials locally (never in chat/git) and re-run this check.

### MedVH v1.0.1 (hallucination benchmark) (`medvh`)

- Access status: **BLOCKED_PENDING_AUTHORIZATION** (HTTP 403). no PhysioNet credentials configured locally
- Requirements: credentialed PhysioNet user; training: CITI "Data or Specimens Only Research"; signed DUA
- License: PhysioNet Credentialed Health Data License 1.5.0 (+ project DUA) (verified from https://physionet.org/content/medvh/1.0.1/)
- Official splits: True; patient identifiers available: False
- Citation DOI: 10.13026/0qtp-3d10 (verification: agent_primary_source)
- Action: Researcher: complete PhysioNet credentialing, the required CITI training and the project DUA, then configure credentials locally (never in chat/git) and re-run this check.

### MIMIC-CXR-JPG v2.1.0 (`mimic_cxr_jpg`)

- Access status: **BLOCKED_PENDING_AUTHORIZATION** (HTTP 403). no PhysioNet credentials configured locally
- Requirements: credentialed PhysioNet user; training: CITI "Data or Specimens Only Research"; signed DUA
- License: PhysioNet Credentialed Health Data License 1.5.0 (+ DUA 1.5.0) (verified from https://physionet.org/content/mimic-cxr-jpg/2.1.0/)
- Official splits: True; patient identifiers available: True
- Citation DOI: 10.13026/jsn5-t979 (verification: agent_primary_source)
- Action: Researcher: complete PhysioNet credentialing, the required CITI training and the project DUA, then configure credentials locally (never in chat/git) and re-run this check.

### ReXVal v1.0.0 (radiologist error annotations) (`rexval`)

- Access status: **BLOCKED_PENDING_AUTHORIZATION** (HTTP 403). no PhysioNet credentials configured locally
- Requirements: credentialed PhysioNet user; training: CITI "Data or Specimens Only Research"; signed DUA
- License: PhysioNet Credentialed Health Data License 1.5.0 (+ DUA) (verified from https://physionet.org/content/rexval-dataset/1.0.0/)
- Official splits: False; patient identifiers available: False
- Citation DOI: 10.13026/2fp8-qr71 (verification: agent_primary_source)
- Action: Researcher: complete PhysioNet credentialing, the required CITI training and the project DUA, then configure credentials locally (never in chat/git) and re-run this check.

### VinDr-CXR v1.0.0 (`vindr_cxr`)

- Access status: **BLOCKED_PENDING_AUTHORIZATION** (HTTP 403). no PhysioNet credentials configured locally
- Requirements: credentialed PhysioNet user; training: CITI "Data or Specimens Only Research"; signed DUA
- License: PhysioNet Credentialed Health Data License 1.5.0 (+ DUA) (verified from https://physionet.org/content/vindr-cxr/1.0.0/)
- Official splits: True; patient identifiers available: False
- Citation DOI: 10.13026/3akn-b287 (verification: agent_primary_source; author names reproduced exactly as garbled on the PhysioNet page - take the corrected list from the Sci Data article before citing.
)
- Action: Researcher: complete PhysioNet credentialing, the required CITI training and the project DUA, then configure credentials locally (never in chat/git) and re-run this check.

## Rules applied

- No credential is requested in chat, stored in code, logs or git; PhysioNet credentials are read from the environment or `~/.netrc` only, at run time.
- Public availability of files is not treated as permission to reuse: every dataset's license is recorded with its verification source.
- Restricted (credentialed) datasets stay BLOCKED_PENDING_AUTHORIZATION until the researcher confirms authorization; adapters for them are tested on synthetic fixtures only.
