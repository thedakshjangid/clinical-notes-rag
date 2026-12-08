"""Score de-identification against the PHI the generator planted.

leak      = a planted identifier still appears in the cleaned note
retention = a clinical fact (drug, dose, diagnosis, lab value) still appears,
            so we know the scrubber did not over-redact.
"""
from __future__ import annotations

import re
from collections import Counter

from cnrag.deid import deidentify, deidentify_v1


def _present(value: str, text: str) -> bool:
    if value.startswith("Age: "):
        return re.search(rf"{re.escape(value)}(?![\d+])", text) is not None
    return re.search(rf"(?<![\w]){re.escape(value)}(?![\w])", text) is not None


def score(notes, fn):
    planted, leaked = Counter(), Counter()
    facts_total = facts_kept = 0
    examples = []
    for n in notes:
        clean = fn(n.text)
        clean = clean[0] if isinstance(clean, tuple) else clean
        for p in n.phi:
            planted[p["type"]] += 1
            if _present(p["value"], clean):
                leaked[p["type"]] += 1
                if len(examples) < 5:
                    examples.append({"note": n.note_id, "type": p["type"], "value": p["value"]})
        for v in n.facts.values():
            facts_total += 1
            facts_kept += v.lower() in clean.lower()
    total_p, total_l = sum(planted.values()), sum(leaked.values())
    return {
        "planted": total_p,
        "leaked": total_l,
        "leak_rate": round(total_l / total_p, 4),
        "leaked_by_type": dict(leaked),
        "planted_by_type": dict(planted),
        "fact_retention": round(facts_kept / facts_total, 4),
        "leak_examples": examples,
    }


def run(notes):
    return {"v1_header_only": score(notes, deidentify_v1), "v2_full": score(notes, deidentify)}
