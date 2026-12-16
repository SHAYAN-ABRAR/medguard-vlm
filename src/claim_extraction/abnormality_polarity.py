"""Rule-based abnormality polarity of closed yes/no radiology questions.

For a yes/no question, decides which answer *asserts an abnormality*:

* ``yes_is_abnormal`` - "Is there a pneumothorax?"  ("yes" asserts a finding)
* ``no_is_abnormal``  - "Is the heart size normal?" ("no" asserts a finding)
* ``excluded``        - technique/modality/plane questions, devices and surgery,
  general knowledge, identity or attributes of a presupposed lesion, counts and
  extent, normal-anatomy relations, unhandled negation, conflicting cues and
  visibility questions
* ``unclassified``    - no rule fired (treated as excluded downstream)

Rules read the QUESTION TEXT ONLY - never the reference answer and never a
model output - so polarity cannot leak labels. The rule set is versioned; any
change after a pilot has been run must bump RULES_VERSION and be reported.

This is a transparent heuristic, not a validated clinical NLP tool. Its
decisions on pilot data are written to a local audit file for researcher
review (scripts/build_pilot_claims.py).

Order of evaluation
1. hard exclusions (always applied)
2. negation handling (explicit "is there no evidence of X" / "free of X" -> no_is_abnormal;
   any other negation -> excluded)
3. cues: normality cues (no_is_abnormal) and finding-lexicon cues (yes_is_abnormal);
   both present -> excluded (conflicting); visibility wording + normality cue -> excluded
4. soft exclusions (modality/view, visibility, normal-structure presence) only when no cue fired
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum

RULES_VERSION = "2026-12-16.2"


class Polarity(str, Enum):
    YES_IS_ABNORMAL = "yes_is_abnormal"
    NO_IS_ABNORMAL = "no_is_abnormal"
    EXCLUDED = "excluded"
    UNCLASSIFIED = "unclassified"

    @property
    def usable(self) -> bool:
        return self in {Polarity.YES_IS_ABNORMAL, Polarity.NO_IS_ABNORMAL}

    @property
    def abnormal_answer(self) -> str | None:
        return {"yes_is_abnormal": "yes", "no_is_abnormal": "no"}.get(self.value)


@dataclass(frozen=True)
class PolarityDecision:
    polarity: Polarity
    rule: str
    matched: str | None = None


def _rx(*alternatives: str) -> re.Pattern[str]:
    return re.compile(r"(?:" + "|".join(alternatives) + r")")


# words that may NOT appear between a determiner and a presupposed-lesion noun
_NOT_MODIFIER = (r"image|images|film|films|scan|scans|patient|patient's|picture|x-?rays?|xrays?|ct|mri|"
                 r"radiographs?|cxr|section|study|show|shows|showing|demonstrates?|depicts?|displays?|have|has|"
                 r"appear|appears|reveal|reveals|indicate|indicates|represent|represents|of|in|on|at|with|and|to|"
                 r"from|for|is|are|there|any|evidence|signs?|abdominal|peritoneal|pleural|thoracic|pelvic|oral|nasal")
_PRESUPPOSED_NOUNS = (
    r"lesions?|mass(?:es)?|nodules?|tumou?rs?|fractures?|effusions?|pneumothorax|opacit(?:y|ies)|"
    r"abnormalit(?:y|ies)|findings?|cysts?|hemorrhages?|haemorrhages?|bleeds?|hematomas?|infarcts?|infarctions?|"
    r"abscess(?:es)?|aneurysms?|consolidations?|infiltrates?|densit(?:y|ies)|calcifications?|stones?|calculi|"
    r"obstructions?|collections?|pathology|process|disease|cavity|cavities|metastas[ie]s|enhancement|"
    r"hypodensit(?:y|ies)|hyperdensit(?:y|ies)|hyperintensit(?:y|ies)|hypointensit(?:y|ies)|air-fluid levels?|"
    r"air fluid levels?|fluid collections?|edema|oedema|shift|herniation|dilation|dilatation|enlargement|"
    r"thickening|stranding|problems?|structures?|alterations?")

# ---------------------------------------------------------------------------
# 1. Hard exclusions
# ---------------------------------------------------------------------------
HARD_EXCLUSION_RULES: list[tuple[str, re.Pattern[str]]] = [
    ("technique", _rx(
        r"\b(?:t1|t2|flair|dwi|adc|diffusion[- ]weighted|weighted|gadolinium|iv contrast|oral contrast|"
        r"contrast (?:given|used|applied|administered|agent|medium|media|material)|with contrast|"
        r"without contrast|non-?contrast|post-?contrast|pre-?contrast|contrast-enhanced|contrast enhanced|"
        r"enhanced (?:with|by) (?:iv )?contrast|filled with contrast|contrast phase)\b",
        r"\b(?:axial|coronal|sagittal|saggital|transverse) (?:plane|section|slice|image|view|cut)\b",
        r"\b(?:pa|ap|lateral|frontal|oblique|portable|supine|upright|erect|decubitus|standing) (?:view|film|"
        r"projection|radiograph|image|position|x-?ray|cxr)\b",
        r"\b(?:inspiratory|expiratory) (?:effort|film|view)\b|\bgood (?:inspiration|inspiratory effort|exposure)\b",
        r"\b(?:over|under)-?(?:exposed|penetrated)\b|\bwell (?:penetrated|exposed)\b|\brotated\b",
        r"\bwindow(?:ed|ing)?\b|\bhounsfield\b|\bmotion artifact\b|\bpositioned\b",
    )),
    ("device_or_surgery", _rx(
        r"\b(?:lines?|tubes?|catheters?|intubated|intubation|endotracheal|nasogastric|ng tube|et tube|"
        r"pacemakers?|pacers?|wires?|sternotomy|clips?|staples?|stents?|ports?|picc|cvc|drains?|"
        r"hardware|prosthes[ie]s|implants?|shunts?|electrodes?|devices?|foreign bod(?:y|ies)|"
        r"surgical|post-?surgical|post-?operative|postoperative|surgery|resected|resection|removed|"
        r"\w*ectomy)\b",
    )),
    ("general_knowledge", _rx(
        r"\bcilia\b", r"\bcan (?:an? )?(?:x-?rays?|ct|mri|ultrasound|this|these)\b",
        r"\bcan (?:the |a |an )?[\w -]+ be (?:seen|used|evaluated|assessed|detected|visualized|diagnosed|"
        r"differentiated|made)\b",
        r"\bcause[sd]? (?:a|an|the|by)\b|\bcaused\b|\bcould .* cause\b|\bwould\b|\bshould\b|\bwill\b",
        r"\bsufficient\b|\benough\b|\bappropriate\b|\binappropriately\b|\badequate\b|\bdiagnos(?:e|ed|is|tic|ing)\b",
        r"\bis this (?:an? )?image of\b|\bis this (?:an? |the )?(?:thorax|chest|abdomen|head|brain|pelvis)$",
        r"\bmale\b|\bfemale\b|\bgender\b|\bsex\b|\bage\b|\bold\b|\byoung\b|\bsmoker\b|\bhistory\b",
        r"\bprimary\b|\bsecondary\b|\bbenign\b|\bmalignan(?:t|cy)\b|\btreat\w*\b|\btherapy\b|\bmanaged\b|"
        r"\bprognos\w*\b|\betiology\b|\brecommend\w*\b|\bsuspect(?:ed)?\b|\bfirst imaging\b|\bmodality\b",
    )),
    # identity/characterisation of a demonstrated structure ("Is this a hepatic mass?"):
    # the image shows *something*; the question asks what it is, not whether it exists.
    # "Is this image/film/... abnormal" and "Is this (a) normal ..." are not identity questions.
    ("identity_question", _rx(
        r"^(?:is|are) (?:this|these|that|those|it) (?!(?:an? )?(?:normal|abnormal)\b)"
        r"(?!(?:an? )?(?:(?:normal|abnormal|chest|brain|head|abdominal|plain|frontal|axial) ){0,2}"
        r"(?:images?|films?|pictures?|scans?|x-?rays?|xrays?|radiographs?|cxr|study|studies|ct|mri|patient)\b)",
    )),
    ("presupposed_attribute", _rx(
        r"\b(?:the|this|these|that|those)(?: (?!(?:" + _NOT_MODIFIER + r")\b)[\w'-]+){0,3} (?:"
        + _PRESUPPOSED_NOUNS + r")\b",
        r"\bsolitary\b|\btension\b|\blocul\w*\b|\bone lobe\b|\bconfined\b|\bmore th[ae]n one\b|\bmultiple\b|"
        r"\bconstitute\b|\bsingle\b|\bmultifocal\b|\bunilateral\b|\bbilateral\b|\bseptations?\b|"
        r"\bwell[- ](?:defined|circumscribed|demarcated)\b|\bill[- ]defined\b|\bheterogen\w*\b|\bhomogen\w*\b|"
        r"\bspiculated\b|\blobulated\b|\bsmooth\b|\bcircumscribed\b|\bencapsulated\b|"
        r"\b(?:larger|smaller|bigger) than\b(?! (?:normal|usual|expected))|"
        r"\b(?:greater|more|less) than\b(?! (?:normal|usual|expected|half|50))|"
        r"\bcm\b|\bmm\b|\bcentimet\w*\b|\bmillimet\w*\b|\bother\b|\balso\b|\bbesides\b|\badditional\b|\bas well\b|"
        r"\bequivalent in size to\b|\bsame etiology\b|\binvolve[sd]?\b|\binvolvement\b",
    )),
    ("choice_question", _rx(r"\b(?:left|right) or (?:left|right)\b|\b(?:old|new|acute|chronic) or "
                            r"(?:old|new|acute|chronic)\b|\bor not\b")),
    ("normal_anatomy_or_trauma_history", _rx(
        r"\bright hemidiaphragm (?:higher|elevated relative|above)\b.*\bleft\b",
        r"\b(?:physical )?(?:injury|injuries|injured|damage|damaged|trauma)\b",
        r"\bmirror image\b|\baging\b|\bageing\b",
    )),
]

# ---------------------------------------------------------------------------
# 2. Negation
# ---------------------------------------------------------------------------
NEGATION_CUE = re.compile(r"\b(?:no|not|without|absen(?:t|ce)|free of|negative for|lack(?:s|ing)?|"
                          r"never|none|nothing|isn't|aren't|doesn't|don't)\b|n't\b")
EXPLICIT_NEGATION = _rx(r"\b(?:is|are) there no (?:evidence|sign|signs) of\b", r"\bis there no\b",
                        r"\bare there no\b", r"\bfree of\b")

# ---------------------------------------------------------------------------
# 3a. Normality cues -> "no" asserts an abnormality
# ---------------------------------------------------------------------------
NORMALITY_RULE = _rx(
    r"(?<!than )\bnormal(?:ly)?\b", r"\bunremarkable\b", r"\bwithin normal limits\b", r"\bwnl\b",
    r"\bhealthy\b", r"\bintact\b", r"\bpreserved\b", r"\bsymmetric(?:al)?\b", r"\bsymmetry\b", r"\bclear\b",
    r"\bsharp\b", r"\bequivalent in size\b|\bequal in size\b|\bsame size\b", r"\bunaltered\b", r"\bpatent\b",
    r"\b(?:arter(?:y|ies)|vessels?|veins?|trunk|vasculature) (?:\w+ )?(?:is |are )?open\b|"
    r"\b(?:trunk|vasculature|arter(?:y|ies)|vessels?|veins?) open\b",
    r"\b(?:good|well)[- ](?:\w+[- ]){0,3}?differentiat\w*\b",
    r"\b(?:grey|gray)[- /](?:white|matter)[\w -]* differentiation\b",
    r"\btrachea (?:is |appear )?(?:in the )?midline\b|\bis the trachea midline\b|\bmidline trachea\b",
    r"\b(?:is|are) (?:the )?(?:trachea|mediastinum|heart|septum|falx|midline structures?|nasal septum|"
    r"spinous processes?)(?: \w+)? (?:in the )?midline\b(?! shift)",
)

# ---------------------------------------------------------------------------
# 3b. Finding lexicon -> "yes" asserts an abnormality
# ---------------------------------------------------------------------------
_FINDINGS = [
    # generic
    r"abnormal(?:ity|ities|ly)?", r"patholog(?:y|ic|ical|ies)", r"diseased?", r"lesions?", r"mass(?:es)?",
    r"nodules?", r"nodular(?:ity)?", r"tumou?rs?", r"neoplasms?", r"cancers?", r"carcinomas?",
    r"metasta(?:sis|ses|tic)", r"cysts?", r"cystic", r"pseudoc\w*sts?", r"abscess(?:es)?", r"infections?",
    r"infected", r"infectious", r"inflamm?(?:ation|ed|atory)", r"wrong", r"affected", r"problems?",
    r"anomal(?:y|ies|ous)", r"malformations?", r"(?:space[- ])?occupying", r"growths?", r"irregular(?:ity|ities)?",
    r"altered", r"degenerat\w*", r"ectopic", r"ruptur(?:e|ed|es)", r"swollen", r"swelling",
    r"displac(?:ed|ement)", r"compress(?:ed|ion)", r"lacerat\w*", r"engorge\w*", r"bulging", r"backwards",
    # size
    r"enlarged?", r"enlargement", r"large in size", r"too (?:big|large)", r"increased in size",
    r"size (?:is )?increased", r"increased (?:\w+ )?size", r"size of (?:the )?[\w' -]{1,40}? large",
    r"(?:larger|bigger|greater|smaller|wider|thicker) than (?:normal|usual|expected)",
    r"(?:exceeds?|greater than|more than) (?:half|50)",
    # chest
    r"fractures?d?", r"broken", r"pneumothora(?:x|ces)", r"pneuomothorax", r"effusions?",
    r"consolidat(?:ion|ions|ed)", r"opacit(?:y|ies)", r"opacifi(?:cation|ed)", r"infiltrat(?:e|es|ion|ive)",
    r"atelecta(?:sis|tic)", r"collapsed?", r"cavitary", r"cavitation", r"cavitating",
    r"calcifi(?:cation|cations|ed)", r"cardiomegaly", r"dilat(?:ed|ion|ation)", r"widen(?:ed|ing)",
    r"abnormally wide", r"hyperinflat(?:ed|ion)", r"hyperexpan(?:ded|sion)", r"flatten(?:ed|ing)",
    r"deviat(?:ed|ion)", r"shift(?:ed|ing)?", r"blunt(?:ed|ing)", r"lymphadenopathy", r"adenopathy",
    r"subcutaneous (?:air|emphysema|gas)", r"free (?:air|gas)", r"free (?:\w+ )?fluid",
    r"subdiaphragmatic (?:air|gas|free air)", r"air under the (?:right |left )?(?:hemi)?diaphragm",
    r"pneumoperitoneum", r"pneumomediastinum", r"air in the (?:abdominal|peritoneal) cavity",
    r"air in the peritoneum", r"fluid in the (?:abdominal|peritoneal) cavity", r"intraperitoneal (?:air|fluid)",
    r"interstitial", r"elevat(?:ed|ion)", r"tortu(?:ous|osity)", r"dissections?", r"decreased lung markings",
    r"increased (?:\w+ )?markings", r"decreased aeration", r"pulmonary findings", r"o?edema(?:tous)?",
    r"emphysema(?:tous)?", r"fibro(?:sis|tic)", r"scar(?:ring|s)?", r"granulomas?", r"thicken(?:ed|ing)",
    r"air[- ]fluid levels?", r"hernia(?:s|tion|ted)?", r"bronchiectasis", r"honeycomb(?:ing)?", r"pneumonia",
    r"tuberculosis", r"congest(?:ion|ed|ive)", r"hilar fullness", r"heart failure", r"chf",
    r"fluid in the (?:(?:left|right) )?(?:lungs?|chest|pleural space|pleural cavity|thorax)", r"pleural fluid",
    r"densit(?:y|ies)", r"rib notching", r"cardiac enlargement", r"kerley",
    # head / neuro
    r"ha?emorrhag(?:e|es|ic)", r"bleed(?:s|ing)?", r"ha?ematomas?", r"infarct(?:s|ion|ions|ed)?",
    r"ischemi(?:a|c)", r"strokes?", r"herniat(?:ion|ed)", r"hydrocephalus", r"atroph(?:y|ied|ic)",
    r"mass effect", r"midline shift", r"crossed the midline", r"aneurysm(?:s|al)?", r"occlu(?:sion|sions|ded)",
    r"stenos(?:is|es)", r"stenotic", r"thromb(?:us|osis|i|osed)", r"blood clots?", r"clots?",
    r"blood (?:in|present|products)", r"acute blood", r"dependent layering", r"contusions?",
    r"demyelinat(?:ion|ing)", r"plaques?", r"white matter (?:lesions?|hyperintensit(?:y|ies)|changes?|disease)",
    r"hyperintens(?:e|ity|ities)", r"hypointens(?:e|ity|ities)", r"hypodens(?:e|ity|ities)",
    r"hyperdens(?:e|ity|ities)", r"hypoattenuat\w*", r"hyperattenuations?", r"sinusitis", r"polyps?",
    r"encephal\w+", r"meningiomas?", r"gliomas?", r"glioblastomas?", r"lymphomas?", r"effac(?:ed|ement)",
    r"vasogenic", r"restricted diffusion", r"ring[- ]enhanc\w*", r"blurring",
    # abdomen / pelvis
    r"obstruct(?:ion|ed|ive)", r"obstrution", r"ascites", r"calcul(?:us|i)", r"stones?", r"gallstones?",
    r"(?:chole|nephro|uro)lithiasis", r"hydronephrosis", r"hydroureter", r"appendicitis",
    r"diverticul(?:itis|osis|a|um)", r"pancreatitis", r"cirrho(?:sis|tic)", r"hepatomegaly", r"splenomegaly",
    r"perforat(?:ion|ed)", r"pneumatosis", r"fat stranding", r"stranding", r"volvulus", r"intussusception",
    r"ileus", r"colitis", r"cholecystitis", r"polycystic", r"horseshoe", r"situs inversus", r"fistula",
    r"extravasation", r"leak(?:age|ing)?", r"fluid collections?", r"collections?", r"distend(?:ed|ion)",
    r"distension", r"distention", r"wall thickening", r"lymph nodes? (?:enlarged|enlargement)",
    r"enlarged lymph nodes?", r"hepatic lesions?", r"renal mass", r"fatty liver", r"steatosis",
    r"necro(?:sis|tic)", r"gas in the (?:portal|biliary)", r"air in the (?:portal|biliary)", r"pneumobilia",
    r"free intraperitoneal",
]
FINDING_RULE = re.compile(r"\b(?:" + "|".join(_FINDINGS) + r")\b")

# ---------------------------------------------------------------------------
# 4. Soft exclusions (only when no cue fired)
# ---------------------------------------------------------------------------
_VISIBILITY = (r"\b(?:visuali[sz]ed|visuali[sz]able|visualize|visible|seen|see|shown|displayed|depicted|imaged|"
               r"captured|included|identified|identifiable|identify|evaluat\w*|assess\w*|delineat\w*|appreciat\w*|"
               r"demonstrat\w*|recogni[sz]able|in view|viewed|view|obscured|present in (?:this|the) image|"
               r"located in (?:this|the) image|differentiated)\b")
SOFT_EXCLUSION_RULES: list[tuple[str, re.Pattern[str]]] = [
    ("modality_or_view", _rx(
        r"\b(?:is|was|are) (?:this|these|the image|the images|the film|this image|this film|it|the scan|this scan|"
        r"the study|this study|the radiograph|this radiograph|the x-?ray|this x-?ray)\b.*\b(?:ct|mri?|"
        r"x-?rays?|radiographs?|ultrasound|sonograms?|pet|scans?|contrast|enhanced|axial|coronal|sagittal|"
        r"saggital|planes?|views?|pa|ap|lateral|films?|angiograms?|taken|doppler|fluoroscop\w*|myelogram|"
        r"study)\b",
    )),
    ("visibility", re.compile(_VISIBILITY)),
    ("normal_structure_presence", _rx(
        r"\b(?:is|are) (?:the|this|both) (?:\w+ )?(?:heart|liver|spleen|kidneys?|stomach|brain|lungs?|bladder|aorta|"
        r"trachea|bowel|colon|pancreas|gallbladder|uterus|prostate|spine|organs?|ventricles|hemispheres|ovaries)"
        r" (?:present|there|located|on the|in the|seen)\b",
    )),
]
VISIBILITY_RULE = re.compile(_VISIBILITY)


def normalize_question(text: str) -> str:
    t = text.lower().strip()
    t = t.replace("’", "'").replace("`", "'")
    t = re.sub(r"[\s ]+", " ", t)
    t = re.sub(r"[?.!]+$", "", t).strip()
    return t


def classify_question(text: str) -> PolarityDecision:
    """Return the abnormality polarity of a closed yes/no question (question text only)."""
    q = normalize_question(text)
    if not q:
        return PolarityDecision(Polarity.UNCLASSIFIED, "empty")
    for rule_id, rx in HARD_EXCLUSION_RULES:
        m = rx.search(q)
        if m:
            return PolarityDecision(Polarity.EXCLUDED, rule_id, m.group(0))

    finding = FINDING_RULE.search(q)
    normal = NORMALITY_RULE.search(q)
    explicit = EXPLICIT_NEGATION.search(q)
    negation = NEGATION_CUE.search(q)

    if explicit:
        if finding:
            return PolarityDecision(Polarity.NO_IS_ABNORMAL, "explicit_negation_of_finding",
                                    f"{explicit.group(0)}|{finding.group(0)}")
        return PolarityDecision(Polarity.EXCLUDED, "negation_without_finding", explicit.group(0))
    if negation:
        return PolarityDecision(Polarity.EXCLUDED, "negation_unhandled", negation.group(0))
    if finding and normal:
        return PolarityDecision(Polarity.EXCLUDED, "conflicting_cues", f"{normal.group(0)}|{finding.group(0)}")
    if normal:
        vis = VISIBILITY_RULE.search(q)
        if vis:  # "Is the celiac trunk visualized and patent?" - a "no" may only mean "not visualized"
            return PolarityDecision(Polarity.EXCLUDED, "visibility_with_normality", f"{vis.group(0)}|{normal.group(0)}")
        return PolarityDecision(Polarity.NO_IS_ABNORMAL, "normality", normal.group(0))
    if finding:
        return PolarityDecision(Polarity.YES_IS_ABNORMAL, "finding_lexicon", finding.group(0))
    for rule_id, rx in SOFT_EXCLUSION_RULES:
        m = rx.search(q)
        if m:
            return PolarityDecision(Polarity.EXCLUDED, rule_id, m.group(0))
    return PolarityDecision(Polarity.UNCLASSIFIED, "no_rule")
