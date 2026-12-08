"""Run every evaluation and write reports/metrics.json.

python -m eval.run_eval
"""
from __future__ import annotations

import json
import random
from itertools import product

from cnrag.deid import deidentify
from cnrag.pipeline import build
from cnrag.synth import generate, generate_messy
from eval.phi_eval import run as phi_run, score as phi_score

SECTION_OF = {"anticoagulant": "DISCHARGE MEDICATIONS", "analgesic": "DISCHARGE MEDICATIONS",
              "allergy": "ALLERGIES", "procedure": "PROCEDURE", "diagnosis": "DIAGNOSIS",
              "haemoglobin": "LABS", "creatinine": "LABS", "comorbidity": "DIAGNOSIS"}
DIRECT = {
    "anticoagulant": "What thromboprophylaxis was {pid} discharged on?",
    "analgesic": "What pain relief was {pid} discharged with?",
    "allergy": "What allergies does {pid} have?",
    "procedure": "What procedure did {pid} undergo?",
    "diagnosis": "What was the diagnosis for {pid}?",
    "haemoglobin": "What was the haemoglobin of {pid}?",
    "creatinine": "What was the serum creatinine of {pid}?",
    "comorbidity": "What background conditions does {pid} have?",
}
PARAPHRASE = {
    "anticoagulant": "Which blood thinner should {pid} take at home?",
    "analgesic": "What painkiller is {pid} going home with?",
    "allergy": "Is {pid} allergic to any medicine?",
    "procedure": "What operation did {pid} have?",
    "diagnosis": "What was {pid} admitted for?",
    "haemoglobin": "What was {pid}'s blood count after surgery?",
    "creatinine": "How were {pid}'s kidneys doing?",
    "comorbidity": "Does {pid} have other conditions?",
}

# Written after the synonym map was frozen; the map is NOT edited to fit these.
HELDOUT = {
    "anticoagulant": "What is {pid} taking to prevent clots?",
    "analgesic": "What should {pid} take if the wound hurts?",
    "allergy": "Any drugs {pid} must avoid?",
    "procedure": "Which surgery was performed on {pid}?",
    "diagnosis": "What injury or disease brought {pid} in?",
    "haemoglobin": "Was {pid} anaemic post-op?",
    "creatinine": "What did {pid}'s renal function look like?",
    "comorbidity": "What chronic illnesses does {pid} live with?",
}


def make_questions(notes, n_notes=150, seed=3):
    rng = random.Random(seed)
    qs = []
    for note in rng.sample(notes, n_notes):
        pid = deidentify(note.text)[1]["patient_id"]
        for fact, value in note.facts.items():
            gold = f"{note.note_id}:{SECTION_OF[fact]}"
            for style, tmpl in (("direct", DIRECT), ("paraphrase", PARAPHRASE), ("heldout", HELDOUT)):
                qs.append({"q": tmpl[fact].format(pid=pid), "gold": gold, "value": value,
                           "style": style, "fact": fact})
    return qs


def evaluate(pipe, qs, mode, use_filter, use_expansion):
    res = {}
    for style in ("direct", "paraphrase", "heldout"):
        sub = [q for q in qs if q["style"] == style]
        h1 = h3 = acc = wrong = abst = 0
        for q in sub:
            a = pipe.ask(q["q"], mode=mode, use_filter=use_filter, use_expansion=use_expansion)
            hits = a.get("hits", [])
            h1 += bool(hits) and hits[0] == q["gold"]
            h3 += q["gold"] in hits
            correct = bool(a["answer"]) and q["value"].lower() in a["answer"].lower()
            acc += correct
            abst += a["answer"] is None
            wrong += bool(a["answer"]) and not correct
        n = len(sub)
        res[style] = {"n": n, "hit@1": round(h1 / n, 3), "hit@3": round(h3 / n, 3),
                      "answer_acc": round(acc / n, 3),
                      "abstained": round(abst / n, 3), "wrong_answer": round(wrong / n, 3)}
    return res


def main():
    notes, messy = generate(300), generate_messy(100)
    out = {"phi": phi_run(notes), "phi_heldout_messy_format": phi_score(messy, __import__(
        "cnrag.deid", fromlist=["deidentify"]).deidentify)}
    out["phi_heldout_messy_format"].pop("leak_examples", None)

    pipe, quarantine = build(notes + messy)
    out["gate"] = {"indexed_notes": len({c["meta"]["note_id"] for c in pipe.index.chunks}),
                   "quarantined": len(quarantine),
                   "quarantined_messy": sum(q["note_id"].startswith("M") for q in quarantine),
                   "quarantined_clean_format": sum(q["note_id"].startswith("N") for q in quarantine),
                   "chunks": len(pipe.index.chunks)}

    qs = make_questions(notes)
    out["questions"] = len(qs)
    grid = {}
    for mode, filt, exp in product(("bm25", "dense", "hybrid"), (False, True), (False, True)):
        grid[f"{mode}|filter={filt}|expand={exp}"] = evaluate(pipe, qs, mode, filt, exp)
    out["retrieval"] = grid
    pipe.id_as_filter_only = False
    out["before_fix_id_in_query"] = evaluate(pipe, qs, "hybrid", True, True)
    pipe.id_as_filter_only = True

    fake = [f"PT-{random.Random(i).randrange(16**6):06X}" for i in range(50)]
    fake = [p for p in fake if p not in pipe.known]
    abst = sum(pipe.ask(f"What allergies does {p} have?")["abstained"] is not None for p in fake)
    out["abstain_unknown_patient"] = {"n": len(fake), "abstained": abst}

    with open("reports/metrics.json", "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps({k: v for k, v in out.items() if k != "retrieval"}, indent=1))
    for k, v in grid.items():
        print(f"{k:38s} direct h1={v['direct']['hit@1']:.3f} acc={v['direct']['answer_acc']:.3f} | "
              f"para h1={v['paraphrase']['hit@1']:.3f} h3={v['paraphrase']['hit@3']:.3f} "
              f"acc={v['paraphrase']['answer_acc']:.3f} | held h1={v['heldout']['hit@1']:.3f} acc={v['heldout']['answer_acc']:.3f}")


if __name__ == "__main__":
    main()
