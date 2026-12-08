"""Rule-based de-identification for discharge notes.

Two versions are kept on purpose so the eval can show what the first,
naive version missed:

* deidentify_v1 - only scrubs the labelled header fields.
* deidentify    - also finds identifiers in free text (names repeated in the
  body, relatives, doctors, every date format, phones, emails, ages 90+).

Absolute dates are turned into days relative to admission ("Day +5"), so the
clinical timeline survives while no calendar date reaches the index.
Patients get a stable pseudonym (PT-xxxxxx) from a keyed hash of the MRN, so
the same patient always maps to the same ID but the MRN can't be read back.
"""
from __future__ import annotations

import hashlib
import hmac
import os
import re
from datetime import date, datetime

SECRET = os.environ.get("DEID_KEY", "dev-only-key").encode()

MONTHS = "January|February|March|April|May|June|July|August|September|October|November|December"
DATE_PATTERNS = [
    (re.compile(r"\b(\d{2})/(\d{2})/(\d{4})\b"), lambda m: date(int(m[3]), int(m[2]), int(m[1]))),
    (re.compile(r"\b(\d{2})-([A-Z][a-z]{2})-(\d{4})\b"),
     lambda m: datetime.strptime(m[0], "%d-%b-%Y").date()),
    (re.compile(rf"\b({MONTHS}) (\d{{1,2}}), (\d{{4}})\b"),
     lambda m: datetime.strptime(m[0], "%B %d, %Y").date()),
    (re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b"), lambda m: date(int(m[1]), int(m[2]), int(m[3]))),
]
PHONE = re.compile(r"(?<!\d)(?:\+91[ -]?)?(?:[6-9]\d{4}[ -]?\d{5}|[6-9]\d{2}-\d{3}-\d{4})(?!\d)")
EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b")
MRN = re.compile(r"(?:MRN|Medical Record No\.|MR#)\s*:\s*(\d{6,8})")
PATIENT = re.compile(r"Patient:\s+([A-Z][a-z]+) ([A-Z][a-z]+)")
DOCTOR = re.compile(r"\bDr\. [A-Z][a-z]+")
RELATIVE = re.compile(r"\b(wife|husband|son|daughter|brother|sister) ([A-Z][a-z]+)")
ADDRESS = re.compile(r"Address:\s+[^\n]*?(?=\s{2,}Phone:|\n)")
AGE = re.compile(r"Age: (\d{2,3})")
ORG = re.compile(r"^[^\n]+(?= - Discharge Summary)")


RESIDUAL_DIGITS = re.compile(r"(?<![\w-])\d{6,}(?![\w])")


def safe_to_index(raw: str, clean: str) -> tuple[bool, str]:
    """Fail closed. A note is only indexed if it matches the layout the rules
    were written for AND nothing ID-like survives scrubbing. Anything else is
    quarantined for a human to review."""
    if not PATIENT.search(raw):
        return False, "unrecognised header (no 'Patient:' field)"
    if not MRN.search(raw):
        return False, "no MRN found, cannot pseudonymise"
    if RESIDUAL_DIGITS.search(clean):
        return False, "long digit run survived scrubbing"
    if EMAIL.search(clean):
        return False, "email survived scrubbing"
    return True, "ok"


def pseudonym(mrn: str) -> str:
    return "PT-" + hmac.new(SECRET, mrn.encode(), hashlib.sha256).hexdigest()[:6].upper()


def _find_dates(text: str):
    found = []
    for pat, parse in DATE_PATTERNS:
        for m in pat.finditer(text):
            try:
                found.append((m.start(), m.end(), parse(m)))
            except ValueError:
                pass
    return found


def deidentify_v1(text: str) -> str:
    """Naive version: scrub the labelled header fields only."""
    out = re.sub(r"Patient:\s+[A-Z][a-z]+ [A-Z][a-z]+", "Patient: [NAME]", text)
    out = MRN.sub(lambda m: m[0].replace(m[1], "[ID]"), out)
    out = re.sub(r"DOB: \S+", "DOB: [DATE]", out)
    out = re.sub(r"Phone: \S+", "Phone: [PHONE]", out)
    out = re.sub(r"Email: \S+", "Email: [EMAIL]", out)
    out = ADDRESS.sub("Address: [ADDRESS]", out)
    return out


def deidentify(text: str) -> tuple[str, dict]:
    """Full version. Returns (clean_text, metadata) where metadata holds the
    pseudonymous patient ID and a count of what was removed."""
    counts: dict[str, int] = {}

    def sub(pattern, repl, s, kind):
        new, n = re.subn(pattern, repl, s)
        if n:
            counts[kind] = counts.get(kind, 0) + n
        return new

    m = MRN.search(text)
    pid = pseudonym(m[1]) if m else "PT-UNKNOWN"
    names = set()
    pm = PATIENT.search(text)
    if pm:
        names.update([pm[1], pm[2]])
    names.update(r[2] for r in RELATIVE.finditer(text))

    out = text
    om = ORG.search(out)
    if om:
        out = out.replace(om[0], "[FACILITY]")
        counts["ORG"] = 1
    out = MRN.sub(lambda mm: mm[0].replace(mm[1], pid), out)
    out = sub(ADDRESS, "Address: [ADDRESS]", out, "ADDRESS")
    out = sub(EMAIL, "[EMAIL]", out, "EMAIL")
    out = sub(PHONE, "[PHONE]", out, "PHONE")

    # Dates -> days relative to admission; DOB removed entirely (age is kept).
    adm = re.search(r"Admitted:\s+(.+?)\s{2,}", out)
    adm_dates = _find_dates(adm[1]) if adm else []
    anchor = adm_dates[0][2] if adm_dates else None
    out = re.sub(r"DOB: \S+(?: \d{1,2}, \d{4})?", "DOB: [REMOVED]", out)
    for start, end, d in sorted(_find_dates(out), key=lambda x: -x[0]):
        rel = f"Day {'+' if (d - anchor).days >= 0 else ''}{(d - anchor).days}" if anchor else "[DATE]"
        out = out[:start] + rel + out[end:]
        counts["DATE"] = counts.get("DATE", 0) + 1

    out = sub(AGE, lambda a: "Age: 90+" if int(a[1]) >= 90 else a[0], out, "AGE")
    out = sub(DOCTOR, "Dr. [CLINICIAN]", out, "NAME")
    for nm in sorted(names, key=len, reverse=True):
        out = sub(rf"\b{re.escape(nm)}\b", "[NAME]", out, "NAME")
    out = out.replace("Patient: [NAME] [NAME]", f"Patient: {pid}")
    return out, {"patient_id": pid, "removed": counts}
