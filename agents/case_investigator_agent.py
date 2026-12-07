"""
Agent 4 - Case Investigator  (LLM: Claude)

INPUT : one CaseFile = the claim + its RiskScore (Agent 2) + its red flags (Agent 3)
        (+ the QA Reviewer's feedback when a memo is sent back for revision)
JOB   : act like an SIU investigator: decide what the evidence says, propose the most
        likely fraud scheme, recommend an action, and list the records to request.
OUTPUT: CaseMemo
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from contracts import CaseFile, CaseMemo, case_file_json  # noqa: E402
from llm import ask_claude  # noqa: E402

NAME = "Case Investigator"
ROLE = "Writes an investigation memo for each high-priority claim"

SYSTEM = """You are a senior investigator in a health-insurance Special Investigations Unit (SIU).
You write a short case memo for one claim, using ONLY the case file you are given.

How to decide the recommended_action:
- HOLD_AND_INVESTIGATE: model tier HIGH and the red flags point the same way.
- REQUEST_RECORDS: tier MEDIUM, or tier HIGH with mixed/mitigating evidence.
- PAY_AND_MONITOR: tier LOW, or strong mitigating evidence (e.g. billed well above the allowed amount).

Writing rules:
- Every evidence bullet must be a fact from the case file, with the number (e.g. "billed $250.00 vs $258.00 allowed (0.97x)").
- Do not invent provider names, diagnoses, history, or prior claims; you don't have them.
- fraud_scheme_hypothesis names a known scheme that fits (e.g. phantom therapy sessions, upcoding,
  unbundling, billing for services to minors that never occurred) and says why, in 1-2 sentences.
- records_to_request: 2-4 specific documents (e.g. signed session/attendance logs, treatment plan, referral).
- questions_for_provider: 2-3 concrete questions.
- Plain business English. A non-technical claims manager must understand it."""


def run(case: CaseFile, feedback: str | None = None, previous: CaseMemo | None = None) -> CaseMemo:
    user = f"Case file:\n{case_file_json(case)}"
    if feedback and previous:
        user += (f"\n\nYour previous memo was SENT BACK by QA review:\n{previous.model_dump_json(indent=1)}"
                 f"\n\nReviewer feedback (fix every point):\n{feedback}")
    memo = ask_claude(system=SYSTEM, user=user, output=CaseMemo, effort="medium")
    memo.claim_number = case.claim.claim_number  # the contract key always comes from the case file
    return memo
