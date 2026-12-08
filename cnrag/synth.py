"""Synthetic orthopaedic discharge notes with planted PHI.

Nothing here is real patient data. Every identifier is generated, and the
generator records exactly where each one was planted so the de-identifier
can be scored against ground truth.
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass, field, asdict
from datetime import date, timedelta

FIRST = ["Rahul", "Priya", "Amit", "Sneha", "Vikram", "Anjali", "Rohan", "Kavya",
         "Arjun", "Meera", "Suresh", "Pooja", "Karan", "Nisha", "Aditya", "Divya",
         "John", "Maria", "David", "Sarah", "Imran", "Fatima", "Harpreet", "Lakshmi"]
LAST = ["Sharma", "Patel", "Kulkarni", "Deshpande", "Iyer", "Reddy", "Singh", "Gupta",
        "Joshi", "Nair", "Fernandes", "Khan", "Mehta", "Rao", "Bose", "Chatterjee",
        "Smith", "Gomez", "Pawar", "Shinde"]
DOCTORS = ["Mehta", "Kulkarni", "Rao", "Banerjee", "Thomas", "Verma", "Ghosh", "Pillai"]
HOSPITALS = ["Sahyadri Ortho Centre", "Lakeview General Hospital", "St. Anne's Hospital",
             "City Joint & Spine Clinic"]
STREETS = ["MG Road", "FC Road", "Karve Road", "Baner Road", "Station Road", "Link Road"]
CITIES = ["Pune", "Mumbai", "Nashik", "Nagpur", "Kolhapur"]
RELATIONS = ["wife", "husband", "son", "daughter", "brother", "sister"]

PROCEDURES = [
    ("total knee arthroplasty", "osteoarthritis of the right knee"),
    ("anterior cruciate ligament reconstruction", "complete ACL tear of the left knee"),
    ("arthroscopic rotator cuff repair", "full-thickness supraspinatus tear"),
    ("total hip arthroplasty", "avascular necrosis of the femoral head"),
    ("open reduction and internal fixation of the distal radius", "displaced distal radius fracture"),
    ("arthroscopic partial meniscectomy", "medial meniscus tear"),
]
ANTICOAG = ["enoxaparin 40 mg once daily", "apixaban 2.5 mg twice daily",
            "aspirin 150 mg once daily", "rivaroxaban 10 mg once daily"]
ANALGESIC = ["paracetamol 1 g every 8 hours", "tramadol 50 mg every 12 hours as needed",
             "etoricoxib 90 mg once daily"]
ALLERGIES = ["penicillin (rash)", "sulfa drugs (hives)", "ibuprofen (bronchospasm)",
             "latex (contact dermatitis)", "no known drug allergies"]
COMORBID = ["type 2 diabetes", "hypertension", "hypothyroidism", "asthma", "no major comorbidities"]


@dataclass
class Note:
    note_id: str
    text: str
    phi: list = field(default_factory=list)      # [{"type", "value"}] planted identifiers
    facts: dict = field(default_factory=dict)    # gold answers for eval questions


def _fmt_date(d: date, rng: random.Random) -> str:
    style = rng.randrange(4)
    if style == 0:
        return d.strftime("%d/%m/%Y")
    if style == 1:
        return d.strftime("%d-%b-%Y")
    if style == 2:
        return d.strftime("%B %d, %Y").replace(" 0", " ")
    return d.strftime("%Y-%m-%d")


def _phone(rng):
    n = f"{rng.choice('6789')}{rng.randrange(10**8, 10**9)}"
    style = rng.randrange(3)
    if style == 0:
        return n
    if style == 1:
        return f"+91 {n[:5]} {n[5:]}"
    return f"{n[:3]}-{n[3:6]}-{n[6:]}"


def make_note(i: int, rng: random.Random) -> Note:
    first, last = rng.choice(FIRST), rng.choice(LAST)
    name = f"{first} {last}"
    age = rng.choice([rng.randrange(22, 89), rng.randrange(90, 97)]) if rng.random() < 0.08 \
        else rng.randrange(22, 89)
    admit = date(2026, 1, 1) + timedelta(days=rng.randrange(0, 300))
    discharge = admit + timedelta(days=rng.randrange(1, 6))
    followup = discharge + timedelta(days=rng.choice([10, 14, 21]))
    dob = date(admit.year - age, rng.randrange(1, 13), rng.randrange(1, 28))
    mrn = str(rng.randrange(10**6, 10**8))
    phone = _phone(rng)
    rel = rng.choice(RELATIONS)
    rel_name = rng.choice(FIRST)
    rel_phone = _phone(rng)
    email = f"{first.lower()}.{last.lower()}{rng.randrange(10, 99)}@gmail.com"
    addr = f"{rng.randrange(1, 300)}, {rng.choice(STREETS)}, {rng.choice(CITIES)} {rng.randrange(411001, 411062)}"
    doc = rng.choice(DOCTORS)
    hosp = rng.choice(HOSPITALS)
    proc, dx = rng.choice(PROCEDURES)
    anticoag, analg = rng.choice(ANTICOAG), rng.choice(ANALGESIC)
    allergy, comorbid = rng.choice(ALLERGIES), rng.choice(COMORBID)
    hb = round(rng.uniform(9.5, 15.5), 1)
    cr = round(rng.uniform(0.6, 1.9), 2)
    mrn_label = rng.choice(["MRN", "Medical Record No.", "MR#"])

    d_admit, d_dis, d_fu, d_dob = (_fmt_date(x, rng) for x in (admit, discharge, followup, dob))
    text = (
        f"{hosp} - Discharge Summary\n"
        f"Patient: {name}    {mrn_label}: {mrn}    DOB: {d_dob}    Age: {age}\n"
        f"Address: {addr}    Phone: {phone}    Email: {email}\n"
        f"Admitted: {d_admit}    Discharged: {d_dis}    Consultant: Dr. {doc}\n\n"
        f"DIAGNOSIS:\n{dx.capitalize()}. Background of {comorbid}.\n\n"
        f"PROCEDURE:\nUnderwent {proc} on {d_admit} under spinal anaesthesia. "
        f"Mr./Ms. {last} tolerated the procedure well.\n\n"
        f"ALLERGIES:\n{allergy.capitalize()}.\n\n"
        f"LABS:\nHaemoglobin {hb} g/dL on day 1 post-op. Serum creatinine {cr} mg/dL.\n\n"
        f"DISCHARGE MEDICATIONS:\nThromboprophylaxis with {anticoag} for 14 days. "
        f"Pain relief: {analg}.\n\n"
        f"FOLLOW-UP:\nReview with Dr. {doc} on {d_fu} for wound check and suture removal. "
        f"Patient's {rel} {rel_name} ({rel_phone}) will accompany {first}.\n"
    )
    phi = [
        {"type": "NAME", "value": name}, {"type": "NAME", "value": first},
        {"type": "NAME", "value": last}, {"type": "NAME", "value": rel_name},
        {"type": "NAME", "value": f"Dr. {doc}"},
        {"type": "ID", "value": mrn}, {"type": "DATE", "value": d_dob},
        {"type": "DATE", "value": d_admit}, {"type": "DATE", "value": d_dis},
        {"type": "DATE", "value": d_fu}, {"type": "PHONE", "value": phone},
        {"type": "PHONE", "value": rel_phone}, {"type": "EMAIL", "value": email},
        {"type": "ADDRESS", "value": addr}, {"type": "ORG", "value": hosp},
    ]
    if age >= 90:
        phi.append({"type": "AGE90", "value": f"Age: {age}"})
    facts = {"procedure": proc, "diagnosis": dx, "anticoagulant": anticoag,
             "analgesic": analg, "allergy": allergy, "comorbidity": comorbid,
             "haemoglobin": f"{hb}", "creatinine": f"{cr}"}
    return Note(note_id=f"N{i:04d}", text=text, phi=phi, facts=facts)


def make_messy_note(i: int, rng: random.Random) -> Note:
    """Held-out style the de-identifier was NOT written against: different
    labels, ordinal dates, 'Dr' without a dot, a hospital UHID, etc."""
    first, last = rng.choice(FIRST), rng.choice(LAST)
    admit = date(2026, 1, 1) + timedelta(days=rng.randrange(0, 300))
    day = admit.day
    suffix = "th" if 11 <= day <= 13 else {1: "st", 2: "nd", 3: "rd"}.get(day % 10, "th")
    d_admit = f"{day}{suffix} {admit.strftime('%b %Y')}"
    uhid = str(rng.randrange(10**7, 10**8))
    phone = _phone(rng)
    doc = rng.choice(DOCTORS)
    rel_name = rng.choice(FIRST)
    proc, dx = rng.choice(PROCEDURES)
    anticoag = rng.choice(ANTICOAG)
    text = (
        f"DISCHARGE NOTE\nName - {last}, {first}    UHID {uhid}\n"
        f"Mob {phone}    seen by Dr {doc}\n\n"
        f"DIAGNOSIS:\n{dx.capitalize()}.\n\n"
        f"PROCEDURE:\n{proc.capitalize()} done on {d_admit}.\n\n"
        f"DISCHARGE MEDICATIONS:\n{anticoag.capitalize()}.\n\n"
        f"FOLLOW-UP:\nmother {rel_name} to bring {first} back in 2 weeks.\n"
    )
    phi = [{"type": "NAME", "value": first}, {"type": "NAME", "value": last},
           {"type": "NAME", "value": rel_name}, {"type": "NAME", "value": f"Dr {doc}"},
           {"type": "ID", "value": uhid}, {"type": "DATE", "value": d_admit},
           {"type": "PHONE", "value": phone}]
    facts = {"procedure": proc, "diagnosis": dx, "anticoagulant": anticoag}
    return Note(note_id=f"M{i:04d}", text=text, phi=phi, facts=facts)


def generate_messy(n: int = 100, seed: int = 99) -> list[Note]:
    rng = random.Random(seed)
    return [make_messy_note(i, rng) for i in range(n)]


def generate(n: int = 300, seed: int = 7) -> list[Note]:
    rng = random.Random(seed)
    return [make_note(i, rng) for i in range(n)]


if __name__ == "__main__":
    notes = generate()
    with open("data/synthetic_notes.jsonl", "w") as f:
        for nt in notes:
            f.write(json.dumps(asdict(nt)) + "\n")
    print(f"wrote {len(notes)} synthetic notes")
    print(notes[0].text)
