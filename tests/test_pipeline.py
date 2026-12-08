import re
import json

import pytest

from cnrag.deid import deidentify, deidentify_v1, pseudonym, safe_to_index
from cnrag.pipeline import build
from cnrag.retrieve import chunk_note, content_tokens, expand
from cnrag.synth import generate, generate_messy
from eval.phi_eval import score


@pytest.fixture(scope="module")
def notes():
    return generate(40)


@pytest.fixture(scope="module")
def pipe(notes, tmp_path_factory):
    p, _ = build(notes)
    p.audit_path = str(tmp_path_factory.mktemp("audit") / "audit.jsonl")
    return p


def test_no_planted_phi_survives_full_deid(notes):
    assert score(notes, deidentify)["leaked"] == 0


def test_header_only_version_leaks(notes):
    assert score(notes, deidentify_v1)["leak_rate"] > 0.5


def test_clinical_facts_survive(notes):
    assert score(notes, deidentify)["fact_retention"] == 1.0


def test_dates_become_relative_days(notes):
    clean, _ = deidentify(notes[0].text)
    assert "Admitted: Day +0" in clean and "2026" not in clean


def test_pseudonym_is_stable_and_hides_mrn():
    assert pseudonym("12345678") == pseudonym("12345678")
    assert "12345678" not in pseudonym("12345678")


def test_age_over_89_is_bucketed():
    text = re.sub(r"Age: \d+", "Age: 94", generate(1)[0].text, count=1)
    clean = deidentify(text)[0]
    assert "Age: 90+" in clean and "Age: 94" not in clean


def test_unrecognised_format_is_quarantined():
    messy = generate_messy(5)
    for n in messy:
        clean, _ = deidentify(n.text)
        assert safe_to_index(n.text, clean)[0] is False


def test_chunks_carry_patient_metadata(notes):
    clean, meta = deidentify(notes[0].text)
    chunks = chunk_note(clean, meta["patient_id"], notes[0].note_id)
    assert {c["meta"]["section"] for c in chunks} >= {"DIAGNOSIS", "LABS", "ALLERGIES"}
    assert all(c["meta"]["patient_id"] == meta["patient_id"] for c in chunks)


def test_answer_cites_correct_section(notes, pipe):
    n = notes[3]
    pid = deidentify(n.text)[1]["patient_id"]
    a = pipe.ask(f"What allergies does {pid} have?")
    assert a["citation"] == f"{n.note_id}:ALLERGIES"
    assert n.facts["allergy"].lower() in a["answer"].lower()


def test_filter_keeps_results_inside_one_patient(notes, pipe):
    pid = deidentify(notes[5].text)[1]["patient_id"]
    a = pipe.ask(f"What was the serum creatinine of {pid}?")
    assert all(h.startswith(notes[5].note_id) for h in a["hits"])


def test_unknown_patient_abstains(pipe):
    a = pipe.ask("What allergies does PT-000000 have?")
    assert a["answer"] is None and a["abstained"] == "unknown patient ID"


def test_audit_log_records_queries_without_raw_phi(notes, pipe):
    pid = deidentify(notes[1].text)[1]["patient_id"]
    pipe.ask(f"What procedure did {pid} undergo?")
    rows = [json.loads(l) for l in open(pipe.audit_path)]
    assert rows[-1]["q_patient"] == pid
    first_name = notes[1].phi[1]["value"]
    assert first_name not in json.dumps(rows)


def test_stopwords_removed_and_expansion_adds_terms():
    assert "of" not in content_tokens("haemoglobin of the patient")
    assert "creatinine" in expand("how are the kidneys")
