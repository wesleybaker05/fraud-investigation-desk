"""
Agent 1 - Intake Agent  (tools: pandas validation rules)

INPUT : a raw batch of claims (uploaded CSV/Excel or pulled from the incoming queue)
JOB   : check every row against the claim contract, fix what can be fixed safely,
        reject what can't, and explain each decision. Same rules as Project A, Phase 1.
OUTPUT: IntakeReport -> clean Claim records + a list of data issues
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from contracts import Claim, DataIssue, IntakeReport

NAME = "Intake Agent"
ROLE = "Validates and cleans the incoming claim batch"
REF = json.loads((Path(__file__).resolve().parents[1] / "data" / "reference_stats.json").read_text())
KNOWN_SPECIALTIES = set(REF["specialties"])
REQUIRED = ["claim_number", "specialty", "billed_amount", "allowed_amount", "provider_gender"]
ALIASES = {"claim": "claim_number", "claim_id": "claim_number", "billed": "billed_amount",
           "allowed": "allowed_amount", "age": "member_age", "gender": "provider_gender",
           "distance": "drive_distance", "date": "process_date"}


def run(raw: pd.DataFrame) -> IntakeReport:
    df = raw.copy()
    df.columns = [ALIASES.get(c.strip().lower().replace(" ", "_"), c.strip().lower().replace(" ", "_"))
                  for c in df.columns]
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"The file is missing required column(s): {', '.join(missing)}. "
                         f"Expected: {', '.join(REQUIRED)} (+ optional member_age, process_date, drive_distance).")

    claims, issues, seen = [], [], set()
    for i, row in df.reset_index(drop=True).iterrows():
        r = i + 2  # spreadsheet row number (header is row 1)
        try:
            num = int(row["claim_number"])
        except (TypeError, ValueError):
            issues.append(DataIssue(row=r, problem="Claim number is missing or not a number", action="rejected"))
            continue
        if num in seen:
            issues.append(DataIssue(row=r, claim_number=num, problem="Duplicate claim number", action="rejected"))
            continue

        spec = str(row["specialty"]).strip().upper()
        if spec not in KNOWN_SPECIALTIES:
            issues.append(DataIssue(row=r, claim_number=num, problem=f"Unknown specialty '{row['specialty']}'",
                                    action="rejected"))
            continue
        billed, allowed = pd.to_numeric(row["billed_amount"], errors="coerce"), pd.to_numeric(row["allowed_amount"], errors="coerce")
        if not (billed > 0 and allowed > 0):
            issues.append(DataIssue(row=r, claim_number=num,
                                    problem=f"Billed (${billed}) and allowed (${allowed}) must both be > $0",
                                    action="rejected"))
            continue
        gender = str(row["provider_gender"]).strip().upper()[:1]
        if gender not in ("F", "M"):
            issues.append(DataIssue(row=r, claim_number=num, problem="Provider gender must be F or M",
                                    action="rejected"))
            continue

        age = pd.to_numeric(row.get("member_age", np.nan), errors="coerce")
        imputed = False
        if pd.isna(age) or not 0 <= age <= 100:
            problem = "Member age missing" if pd.isna(age) else f"Impossible member age ({age:.0f})"
            age, imputed = _specialty_median_age(spec), True
            issues.append(DataIssue(row=r, claim_number=num, action="fixed",
                                    problem=f"{problem}: set to the {spec.title()} median age ({age:.0f})"))

        date = pd.to_datetime(row.get("process_date", pd.NaT), errors="coerce")
        if pd.isna(date):
            date = pd.Timestamp.today().normalize()
            issues.append(DataIssue(row=r, claim_number=num, action="fixed",
                                    problem="Process date missing: used today's date"))
        dist = pd.to_numeric(row.get("drive_distance", np.nan), errors="coerce")
        if pd.isna(dist) or dist < 0:
            dist = 2.0  # history median

        claims.append(Claim(claim_number=num, process_date=date.strftime("%Y-%m-%d"), month=date.month,
                            specialty=spec, billed_amount=round(float(billed), 2),
                            allowed_amount=round(float(allowed), 2), drive_distance=float(dist),
                            provider_gender=gender, member_age=float(age), age_imputed=imputed))
        seen.add(num)

    return IntakeReport(rows_received=len(df), claims=claims, issues=issues)


def _specialty_median_age(spec: str) -> float:
    """Project A rule: impute missing ages with the specialty's median age (from history)."""
    return round(float(REF["specialties"][spec]["median_age"]))
