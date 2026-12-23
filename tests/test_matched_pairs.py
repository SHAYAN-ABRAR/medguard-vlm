"""Matched-pair pools on ARTIFICIAL data only: which labels count, how films are matched, and what is refused."""

import contextlib
import csv
import gzip
import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from evaluation.protocol_tools import load_locked
from src.datasets.matched_pairs import (VINDR_LOCAL, Film, balance, draw_unmatched, drop_near_duplicates, match_pairs, mimic_films,
                                        one_film_per_patient, vindr_films)
from src.datasets.synthetic_fixtures import make_vindr_pairs
from src.models.base import GenerationOutput, GenerationResult, VisionLanguageModel
from src.utils.config import load_yaml
from src.utils.privacy import AUTHORIZED_ENV_VAR

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import analyze_matched_pairs  # noqa: E402
import build_matched_pairs  # noqa: E402
import run_matched_pairs  # noqa: E402

ASK = "Is there {finding} in this chest X-ray?"
HEART = ("Cardiomegaly", "Is there cardiomegaly in this chest X-ray?")
FLUID = ("Pleural effusion", "Is there a pleural effusion in this chest X-ray?")
RULES = {"other_findings_max": 1.0, "exact": ["view", "sex"], "calipers": {"log_aspect": 0.05, "age": 10}}


def vindr_csv(root, votes, columns=VINDR_LOCAL):
    """votes: image -> one character per reader for Cardiomegaly ("-" is an empty cell)."""
    (root / "annotations").mkdir(parents=True, exist_ok=True)
    with open(root / "annotations" / "image_labels_train.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["image_id", "rad_ID", *columns, "No finding"])
        for image, marks in votes.items():
            for reader, mark in enumerate(marks):
                w.writerow([image, f"R{reader}", *(mark.replace("-", "") if c == "Cardiomegaly" else 0 for c in columns), 0])


def film(name, answers, profile=None, **traits):
    return Film(group=name, path=f"train/{name}.dicom", answers=answers, profile=profile or {}, traits=traits)


def test_only_unanimous_explicit_labels_are_eligible(tmp_path):
    vindr_csv(tmp_path, {"a": "111", "b": "000", "c": "110", "d": "00-", "e": "00", "f": "0000"})
    films, dropped = vindr_films(tmp_path, {"Cardiomegaly": "cardiomegaly"}, ASK)
    assert {f.path: f.answers for f in films} == {"train/a.dicom": {HEART: "yes"}, "train/b.dicom": {HEART: "no"}}
    assert dropped == {"readers disagree": 1, "a reader left the label empty": 1, "not read by exactly three readers": 2}


def test_film_keys_are_pseudonymous(tmp_path):
    vindr_csv(tmp_path, {"syn-image-0001": "111"})
    (only,), _ = vindr_films(tmp_path, {"Cardiomegaly": "cardiomegaly"}, ASK)
    assert only.group.startswith("image_") and "0001" not in only.group


def test_the_official_test_labels_are_never_opened(tmp_path):
    vindr_csv(tmp_path, {"a": "111"})
    (tmp_path / "annotations" / "image_labels_test.csv").mkdir()                # opening this would raise
    assert len(vindr_films(tmp_path, {"Cardiomegaly": "cardiomegaly"}, ASK)[0]) == 1


def test_a_label_column_that_the_file_lacks_is_an_error_not_a_negative(tmp_path):
    vindr_csv(tmp_path, {"a": "111"}, columns=[c for c in VINDR_LOCAL if c != "Pneumothorax"])
    for wanted in ("Pneumothorax", "Cardiomegaly"):                             # asked about, or only matched on
        with pytest.raises(KeyError, match="Pneumothorax"):
            vindr_films(tmp_path, {wanted: "x"}, ASK)


def test_mimic_answers_need_both_report_labellers_to_agree_explicitly(tmp_path):
    from src.datasets.schema import MedicalSample, TaskType, normalize_split

    def question(study, answer, attribute="pleural effusion", split="train"):
        return MedicalSample(dataset_name="d", dataset_version="v", sample_id=f"{study}{answer}{attribute}", task_type=TaskType.VQA,
                             split=normalize_split(split), source_split=split, license_reference="x", access_category="synthetic",
                             patient_id=f"p{study}", study_id=study, image_id=f"i{study}", local_image_path=f"files/{study}.jpg",
                             question="free wording", reference_answer=answer, answer_type="closed",
                             extra={"content_type": "presence", "template": "Is there ${attribute}?",
                                    "template_arguments": {"object": {}, "attribute": {"0": attribute}}})

    def table(name, rows):
        with gzip.open(tmp_path / f"mimic-cxr-2.0.0-{name}.csv.gz", "wt", newline="", encoding="utf-8") as fh:
            csv.writer(fh).writerows(rows)

    chexpert = {"s1": "1.0", "s2": "0.0", "s3": "", "s4": "-1.0", "s5": "0.0", "s6": "1.0"}
    negbio = {"s1": "1.0", "s2": "0.0", "s3": "", "s4": "-1.0", "s5": "", "s6": "1.0"}
    for name, col in (("chexpert", chexpert), ("negbio", negbio)):
        table(name, [["subject_id", "study_id", "Pleural Effusion", "Edema"]] + [[f"p{s}", s, v, "1.0"] for s, v in col.items()])
    table("metadata", [["dicom_id", "ViewPosition", "Rows", "Columns"]] + [[f"i{s}", "LATERAL" if s == "s6" else "PA", 2000, 1600] for s in chexpert])
    asked = [question("s1", "yes"), question("s2", "no"), question("s3", "no"), question("s4", "no"), question("s5", "no"), question("s6", "yes")]
    films, dropped = mimic_films(asked, tmp_path, {"pleural effusion": "Pleural Effusion"})
    assert {f.path: list(f.answers.values()) for f in films} == {"files/s1.jpg": ["yes"], "files/s2.jpg": ["no"]}
    assert dropped == {"the report labels do not state the same answer explicitly": 3, "not a frontal view": 1}
    assert films[0].profile == {"Pleural Effusion": 1.0, "Edema": 1.0} and films[0].traits["view"] == "PA"
    with pytest.raises(RuntimeError, match="Phase C"):
        mimic_films([question("s1", "yes", split="test")], tmp_path, {"pleural effusion": "Pleural Effusion"})


def test_a_pair_is_one_question_with_opposite_answers_and_no_film_is_reused():
    rng = np.random.default_rng(0)
    films = [film(f"f{i:03d}", {HEART: rng.choice(["yes", "no"]), FLUID: rng.choice(["yes", "no", "no", "no"])}) for i in range(80)]
    pairs = match_pairs(films, RULES, seed=1)
    used = [f.group for p in pairs for f in (p["yes"], p["no"])]
    assert len(used) == len(set(used)) and len(pairs) > 30
    for p in pairs:
        key = (p["finding"], p["question"])
        assert p["yes"].answers[key] == "yes" and p["no"].answers[key] == "no"
    assert {p["finding"] for p in pairs} == {"Cardiomegaly", "Pleural effusion"}


def test_matching_does_not_depend_on_file_order_and_respects_the_cap():
    films = [film(f"f{i:03d}", {HEART: "yes" if i % 2 else "no"}) for i in range(40)]
    names = lambda ps: [(p["yes"].group, p["no"].group) for p in ps]  # noqa: E731
    first = match_pairs(films, RULES, seed=3, cap=7)
    assert len(first) == 7 and names(first) == names(match_pairs(films[::-1], RULES, seed=3, cap=7))


@pytest.mark.parametrize("other, allowed", [
    (dict(view="PA", sex="F", log_aspect=0.12, age=58), True),
    (dict(view="AP", sex="F", log_aspect=0.12, age=58), False),                 # view
    (dict(view="PA", sex=None, log_aspect=0.12, age=58), False),                # known sex against unknown sex
    (dict(view="PA", sex="F", log_aspect=0.20, age=58), False),                 # shape of the film
    (dict(view="PA", sex="F", log_aspect=0.12, age=None), False),               # known age against unknown age
    (dict(view="PA", sex="F", log_aspect=0.12, age=75), False),
])
def test_films_are_paired_only_within_the_matching_limits(other, allowed):
    a = film("a", {HEART: "yes"}, view="PA", sex="F", log_aspect=0.10, age=50)
    assert len(match_pairs([a, film("b", {HEART: "no"}, **other)], RULES, seed=0)) == allowed


def test_the_partner_with_the_most_similar_other_findings_is_chosen():
    sick = {"Cardiomegaly": 1.0, "Pleural effusion": 1.0, "Pulmonary fibrosis": 1.0}
    a = film("a", {HEART: "yes"}, sick)
    healthy = film("b", {HEART: "no"}, {"Cardiomegaly": 0.0, "Pleural effusion": 0.0, "Pulmonary fibrosis": 0.0})
    also_sick = film("c", {HEART: "no"}, {**sick, "Cardiomegaly": 0.0, "Pleural effusion": 2 / 3})
    assert [p["no"].group for p in match_pairs([a, healthy, also_sick], RULES, seed=0)] == ["c"]
    assert match_pairs([a, healthy], RULES, seed=0) == []                       # two other findings differ: over the limit


def test_the_most_pairs_are_kept_when_partners_are_scarce():
    old, young = film("a", {HEART: "yes"}, age=60), film("b", {HEART: "yes"}, age=52)
    either, only_old = film("c", {HEART: "no"}, age=56), film("d", {HEART: "no"}, age=69)
    assert len(match_pairs([old, young, either, only_old], RULES, seed=0)) == 2  # a greedy pass would give c to a and strand b


def test_one_film_per_patient_and_near_duplicates_leave_together():
    twice = [film("p1", {HEART: "yes"}), film("p1", {HEART: "no"}), film("p2", {HEART: "no"})]
    assert sorted(f.group for f in one_film_per_patient(twice, seed=0)) == ["p1", "p2"]
    chain = [film(n, {HEART: "no"}) for n in "abc"]
    hashes = {"train/a.dicom": "0000000000000000", "train/b.dicom": "0000000000000007", "train/c.dicom": "000000000000003f"}
    assert [f.group for f in drop_near_duplicates(chain, hashes, bits=4)] == ["a", "c"]   # a-b and b-c are close, a-c is not


def test_the_unmatched_sample_keeps_the_pools_own_mix_of_answers():
    films = [film(f"f{i:04d}", {HEART: "yes" if i % 10 == 0 else "no"}) for i in range(2000)]
    drawn = draw_unmatched(films, 500, seed=5)
    assert len({d["film"].group for d in drawn}) == 500
    assert np.mean([d["answer"] == "yes" for d in drawn]) == pytest.approx(0.1, abs=0.04)


def test_balance_reports_a_systematic_difference():
    def pool(shift):
        rng = np.random.default_rng(0)
        return [{"yes": {"traits": {"width": 2000 + shift + rng.normal(0, 100), "sex": "F"}},
                 "no": {"traits": {"width": 2000 + rng.normal(0, 100), "sex": "F"}}} for _ in range(200)]
    assert balance(pool(100))["width"] > 0.7 and abs(balance(pool(0))["width"]) < 0.25
    assert balance(pool(0))["sex"] == 0


# ---------------------------------------------------------------------------
# the three scripts, end to end, on artificial films
# ---------------------------------------------------------------------------
class SquareReader(VisionLanguageModel):
    """Test double that really looks at the film: a listed finding is a bright square in its own grid cell.
    Without a square to see (blank or no film) it falls back on a fixed opinion about the question."""
    name, revision = "square-reader", "test"

    def __init__(self, phrases):
        self.cell = {p: k for k, p in enumerate(phrases)}

    def generate(self, image, question, config):
        k = next(k for p, k in self.cell.items() if p in question)
        z = 1.0 + 0.1 * k
        if image is not None:
            grey = np.asarray(image.convert("L"), dtype=float)
            h, w = grey.shape
            square = grey[h * 4 // 8 + 2:h * 5 // 8 - 2, w * (k + 1) // 8 + 2:w * (k + 2) // 8 - 2].mean()
            z = z if grey.std() < 1 else (square - 190) / 20
        lp = {"yes": -np.log1p(np.exp(-z)), "no": -np.log1p(np.exp(z))}
        out = GenerationOutput(text="yes" if z > 0 else "no", n_generated_tokens=1, sequence_logprob=max(lp.values()), candidate_logprobs=lp)
        return GenerationResult(outputs=[out], model_name=self.name, model_revision=self.revision, prompt_tokens=1, latency_s=0.0,
                                peak_gpu_memory_mb=None, n_inference_calls=1, config={}, total_latency_s=0.0,
                                image_size=image.size if image is not None else None)


@pytest.fixture(scope="module")
def rehearsal(tmp_path_factory):
    """Build the artificial pools once; the scripts write only below a temporary folder."""
    home, mp = tmp_path_factory.mktemp("rehearsal"), pytest.MonkeyPatch()
    mp.delenv(AUTHORIZED_ENV_VAR, raising=False)
    mp.setattr(build_matched_pairs, "INTERIM_DIR", home)
    mp.setattr(run_matched_pairs, "TRACKER", {"runs_dir": home / "runs", "registry_path": home / "registry.csv"})
    mp.setattr(run_matched_pairs, "load_model", lambda key: SquareReader(load_yaml(build_matched_pairs.CONFIG)["datasets"]["vindr_cxr"]["findings"].values()))
    folder, with_every_film = home / "matched_pairs_synthetic" / "vindr_cxr", {}
    with contextlib.redirect_stdout(io.StringIO()) as printed:
        assert build_matched_pairs.main(["--dataset", "vindr_cxr", "--synthetic", "--labels-only"]) == 0
        assert build_matched_pairs.main(["--dataset", "vindr_cxr", "--synthetic"]) == 0
        with_every_film = {p.stem: load_locked(p)["unmatched"] for p in (folder / "pools").glob("*.json")}
        fetched = set((folder / "images.txt").read_text(encoding="utf-8").split())
        for path in (folder / "raw" / "train").iterdir():                       # as if only the requested films had been downloaded
            if f"train/{path.name}" not in fetched:
                path.unlink()
        assert build_matched_pairs.main(["--dataset", "vindr_cxr", "--synthetic"]) == 0
    yield folder, printed.getvalue(), with_every_film
    mp.undo()


def test_the_random_sample_does_not_depend_on_which_films_were_fetched_for_pairs(rehearsal):
    folder, _, with_every_film = rehearsal
    for name, before in with_every_film.items():
        assert load_locked(folder / "pools" / f"{name}.json")["unmatched"] == before and len(before) >= 15


def test_pools_are_locked_separate_and_reported_in_aggregate(rehearsal):
    folder, printed, _ = rehearsal
    pools = {p: load_locked(folder / "pools" / f"{p}.json") for p in ("development", "calibration", "evaluation")}
    groups = {p: [f["group"] for e in c["pairs"] for f in (e["yes"], e["no"])] + [e["film"]["group"] for e in c["unmatched"]] for p, c in pools.items()}
    everyone = sum(groups.values(), [])
    assert len(everyone) == len(set(everyone)) and all(len(c["pairs"]) >= 10 for c in pools.values())
    wanted = (folder / "images.txt").read_text(encoding="utf-8").split()
    assert len(wanted) == len(set(wanted)) and all(w.startswith("train/") for w in wanted)
    assert "synfilm" not in printed and "image_" not in printed.replace("image_gb", "")
    report = json.loads(printed[printed.rindex("\n{\n") + 1:])
    assert "balance" in report["partitions"]["development"] and "balance" not in report["partitions"]["evaluation"]
    assert report["films_lost"]["near-duplicate of another film"] >= 1


def test_the_evaluation_pool_needs_the_researchers_approval_of_that_exact_pool(rehearsal, tmp_path, capsys):
    folder, _, _ = rehearsal
    ask = ["--dataset", "vindr_cxr", "--synthetic", "--model", "qwen2b", "--partition", "evaluation"]
    assert run_matched_pairs.main(ask) == 3
    (tmp_path / "ok.yaml").write_text("approved_by: someone\nevaluation_pool_sha256: '0000'\n", encoding="utf-8")
    assert run_matched_pairs.main([*ask, "--approval", str(tmp_path / "ok.yaml")]) == 3
    assert "Phase C" in capsys.readouterr().out and not list(folder.glob("answers/evaluation*"))


def test_locked_pools_record_every_label_file_they_came_from(rehearsal):
    folder, _, _ = rehearsal
    pool = load_locked(folder / "pools" / "calibration.json")
    assert list(pool["labels_sha256"]) == ["annotations/image_labels_train.csv"]
    assert set(pool["eligible"]) == set(load_yaml(build_matched_pairs.CONFIG)["datasets"]["vindr_cxr"]["findings"])


def test_real_data_is_refused_here(capsys):
    assert build_matched_pairs.main(["--dataset", "vindr_cxr", "--labels-only"]) == 3
    assert run_matched_pairs.main(["--dataset", "vindr_cxr", "--model", "qwen2b", "--partition", "development"]) == 3
    assert analyze_matched_pairs.main(["--dataset", "vindr_cxr", "--partition", "development", "--models", "qwen2b"]) == 3
    assert capsys.readouterr().out.count("BLOCKED") == 3


def test_the_controls_separate_a_model_that_looks_from_one_that_cannot(rehearsal, capsys, monkeypatch):
    folder, _, _ = rehearsal
    monkeypatch.setattr(analyze_matched_pairs, "MIN_PAIRS_PER_FINDING", 3)
    for partition in ("calibration", "development"):
        assert run_matched_pairs.main(["--dataset", "vindr_cxr", "--synthetic", "--model", "qwen2b", "--partition", partition]) == 0
    assert analyze_matched_pairs.main(["--dataset", "vindr_cxr", "--synthetic", "--partition", "development", "--models", "qwen2b", "--bootstrap", "50"]) == 0
    assert "synfilm" not in capsys.readouterr().out
    result = json.loads((folder / "analysis_development.json").read_text(encoding="utf-8"))
    pairs = result["matched_pairs"]
    assert pairs["qwen2b: film"]["both_correct"][0] > 0.95
    assert pairs["qwen2b: no film"]["both_correct"][0] == pairs["qwen2b: blank film"]["both_correct"][0] == 0
    assert pairs["qwen2b: no film"]["error"][0] == 0.5
    assert pairs["question and metadata"]["finding_auroc"][0] == pytest.approx(0.5, abs=0.2)
    assert result["substitution"]["qwen2b"]["accuracy_opposite_label_film"] == pytest.approx(pairs["qwen2b: film"]["error"][0])
    assert set(result["unmatched"]) == {*pairs, "each finding's base rate"}
    assert result["by_finding"] and all(len(m["qwen2b: film"]["both_correct"]) == 3 for m in result["by_finding"].values())
    assert all(result["frozen_threshold"][where]["qwen2b: film, calibrated"]["coverage"][0] > 0.5 for where in ("matched_pairs", "unmatched"))


def test_a_pool_with_few_pairs_still_reports_its_hash(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(build_matched_pairs, "INTERIM_DIR", tmp_path)
    make_vindr_pairs(tmp_path / "matched_pairs_synthetic" / "vindr_cxr" / "raw", list(load_yaml(build_matched_pairs.CONFIG)["datasets"]["vindr_cxr"]["findings"]), n=90)
    assert build_matched_pairs.main(["--dataset", "vindr_cxr", "--synthetic"]) == 0          # the pools are locked by then, so a crash would lose the report
    development = json.loads(capsys.readouterr().out)["partitions"]["development"]
    assert development["pairs"] < 20 and development["auroc_of_question_and_metadata_alone"].startswith("NOT_APPLICABLE") and len(development["pool_sha256"]) == 64


def test_locked_pools_are_never_rebuilt(tmp_path, monkeypatch, capsys):
    raw, home = tmp_path / "raw", tmp_path / "home"
    make_vindr_pairs(raw, list(load_yaml(build_matched_pairs.CONFIG)["datasets"]["vindr_cxr"]["findings"]), n=60)
    monkeypatch.setattr(build_matched_pairs, "folders", lambda *_: (raw, home))              # the path that real data would take
    assert build_matched_pairs.main(["--dataset", "vindr_cxr", "--labels-only"]) == 0 and (home / "images.txt").exists()
    (home / "pools").mkdir()
    (home / "images.txt").unlink()
    for flags in ([], ["--labels-only"]):
        assert build_matched_pairs.main(["--dataset", "vindr_cxr", *flags]) == 2
    assert not (home / "images.txt").exists() and not list((home / "pools").iterdir()) and "refusing" in capsys.readouterr().out


def test_the_frozen_threshold_comes_from_the_calibration_pairs_alone():
    side = lambda name: {"group": name, "path": name, "traits": {"age": 50.0}}  # noqa: E731
    pool = {"pairs": [{"finding": "Cardiomegaly", "question": "q", "yes": side(f"y{i}"), "no": side(f"n{i}")} for i in range(200)], "unmatched": [], "eligible": {}}
    rng = np.random.default_rng(0)

    def answers(scale):
        z = {(c, "q", p[s]["path"]): scale * rng.normal(sign, 1) for p in pool["pairs"] for s, sign in (("yes", 1), ("no", -1)) for c in ("film", "blank film")}
        return {"m": z | {("no film", "q", None): 0.5}}

    r = analyze_matched_pairs.analyse(pool, pool, answers(1.0), answers(0.2), 0.7, n_rep=2, seed=0)      # far less sure on the scored films
    assert r["frozen_threshold"]["matched_pairs"]["m: film, calibrated"]["coverage"][0] < 0.1                               # a threshold refitted there would give 0.7


def test_nothing_is_locked_while_the_rules_are_a_draft(tmp_path, monkeypatch, capsys):
    import yaml

    raw, home = tmp_path / "raw", tmp_path / "home"
    rules = load_yaml(build_matched_pairs.CONFIG)
    make_vindr_pairs(raw, list(rules["datasets"]["vindr_cxr"]["findings"]), n=60)
    monkeypatch.setattr(build_matched_pairs, "folders", lambda *_: (raw, home))              # the path that real data would take
    monkeypatch.setattr(build_matched_pairs, "CONFIG", tmp_path / "rules.yaml")
    assert rules["status"] == "draft"
    for status, locked in (("draft", 0), ("draft", 0), ("approved", 3)):                     # a draft can be tried again; approval locks every partition
        (tmp_path / "rules.yaml").write_text(yaml.safe_dump(rules | {"status": status, "min_long_side": 0}), encoding="utf-8")
        assert build_matched_pairs.main(["--dataset", "vindr_cxr"]) == 0
        report = json.loads(capsys.readouterr().out)
        assert len(list((home / "pools").glob("*.json"))) == locked == sum("pool_sha256" in p for p in report["partitions"].values())
        assert "auroc_of_question_and_metadata_alone" in report["partitions"]["development"]
    assert build_matched_pairs.main(["--dataset", "vindr_cxr"]) == 2
