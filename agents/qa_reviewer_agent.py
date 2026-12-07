"""
Agent 5 - QA Reviewer  (LLM: Claude)  - the "checker" in the router + checker pattern

INPUT : a CaseFile and the Case Investigator's CaseMemo
JOB   : check the memo against the evidence. Every statement must be supported by the case
        file and the recommended action must fit the risk. If not, send it back with
        specific instructions (the orchestrator then asks the Investigator to revise).
OUTPUT: ReviewVerdict (approved / not approved + issues + revision instructions)
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from contracts import CaseFile, CaseMemo, ReviewVerdict, case_file_json  # noqa: E402
from llm import ask_claude  # noqa: E402

NAME = "QA Reviewer"
ROLE = "Fact-checks every memo against the evidence; sends weak work back"

SYSTEM = """You are the quality-assurance reviewer for an insurance Special Investigations Unit.
An investigator wrote a case memo. Before it reaches a human, you check it against the case file.

Reject the memo (approved = false) if ANY of these is true:
1. A number in the memo does not match the case file.
2. The memo states a fact that is not in the case file (invented history, diagnoses, provider details).
3. The recommended action does not fit the evidence: HOLD_AND_INVESTIGATE on a LOW-tier claim,
   PAY_AND_MONITOR on a HIGH-tier claim without strong mitigating evidence, etc.
4. Requested records or questions are vague ("more info") instead of specific documents.

Small wording issues are NOT a reason to reject. If you approve, issues may be empty and
revision_instructions should be "None". If you reject, revision_instructions must say exactly what to change."""


def run(case: CaseFile, memo: CaseMemo) -> ReviewVerdict:
    user = f"Case file:\n{case_file_json(case)}\n\nMemo to review:\n{memo.model_dump_json(indent=1)}"
    verdict = ask_claude(system=SYSTEM, user=user, output=ReviewVerdict, effort="low")
    verdict.claim_number = case.claim.claim_number
    return verdict
