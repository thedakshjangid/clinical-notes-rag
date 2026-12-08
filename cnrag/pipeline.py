"""End-to-end: de-identify -> gate -> chunk -> index -> answer with citations.

Answers are extractive: the system returns the sentence from the retrieved
note section that best matches the question, plus a citation. It never
writes clinical content of its own, and it abstains when the patient is
unknown or nothing matches well enough. Every query goes to an audit log.
"""
from __future__ import annotations

import json
import re
import time

from .deid import deidentify, safe_to_index
from .retrieve import PID, Index, chunk_note, expand, tokenize

SENT = re.compile(r"(?<=\.)\s+")
STOP = {"what", "was", "the", "is", "did", "for", "of", "on", "pt", "does", "have", "with", "which", "how", "any", "to", "at", "after", "going", "home", "should", "take", "were", "doing"}


def build(notes, path=None):
    chunks, quarantine, known = [], [], set()
    for n in notes:
        clean, meta = deidentify(n.text)
        ok, why = safe_to_index(n.text, clean)
        if not ok:
            quarantine.append({"note_id": n.note_id, "reason": why})
            continue
        known.add(meta["patient_id"])
        chunks.extend(chunk_note(clean, meta["patient_id"], n.note_id))
    return Pipeline(Index(chunks, path=path), known), quarantine


class Pipeline:
    def __init__(self, index: Index, known_patients: set, audit_path: str | None = None,
                 id_as_filter_only: bool = True):
        self.index, self.known, self.audit_path = index, known_patients, audit_path
        self.id_as_filter_only = id_as_filter_only

    def _audit(self, row):
        if self.audit_path:
            with open(self.audit_path, "a") as f:
                f.write(json.dumps(row) + "\n")

    def ask(self, question: str, role: str = "clinician", mode: str = "hybrid",
            use_filter: bool = True, use_expansion: bool = True, min_overlap: float = 0.5):
        m = PID.search(question)
        pid = m[0] if m else None
        if pid and pid not in self.known:
            ans = {"answer": None, "abstained": "unknown patient ID", "citation": None}
            self._audit({"t": time.time(), "role": role, "q_patient": pid, "returned": [], **ans})
            return ans
        q = expand(question) if use_expansion else question
        if pid and use_filter and self.id_as_filter_only:
            # The ID picks the patient through the metadata filter; left in
            # the query it dominates ranking and short sections win.
            q = q.replace(pid, " ")
        fn = {"hybrid": self.index.hybrid, "bm25": self.index.sparse, "dense": self.index.dense}[mode]
        hits = fn(q, k=3, patient_id=pid if use_filter else None)
        if not hits:
            return {"answer": None, "abstained": "no match", "citation": None, "hits": []}
        top = self.index.by_id[hits[0][0]]
        body = top["text"].split(": ", 1)[1]
        qstem = {t[:5] for t in tokenize(q)} - STOP
        sec_bonus = 0.5 * len(qstem & {t[:5] for t in tokenize(top["meta"]["section"])})
        best, best_ov = None, 0.0
        for s in SENT.split(body):
            ov = len(qstem & {t[:5] for t in tokenize(s)}) + sec_bonus
            if ov > best_ov:
                best, best_ov = s, ov
        if best is None or best_ov < min_overlap:
            ans = {"answer": None, "abstained": "low evidence", "citation": top["id"]}
        else:
            ans = {"answer": best, "abstained": None, "citation": top["id"]}
        ans["hits"] = [h[0] for h in hits]
        self._audit({"t": time.time(), "role": role, "q_patient": pid, "returned": ans["hits"],
                     "abstained": ans["abstained"]})
        return ans
