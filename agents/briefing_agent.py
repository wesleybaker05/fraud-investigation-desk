"""
Agent 6 - Briefing Writer  (LLM: Claude)

INPUT : everything the other agents produced: intake report, risk tiers, batch patterns,
        and the reviewed case memos
JOB   : write the one-page briefing an SIU manager reads before deciding what to work today
OUTPUT: Briefing
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from contracts import Briefing, CaseFile, IntakeReport, PatternReport, RiskReport  # noqa: E402
from llm import ask_claude  # noqa: E402

NAME = "Briefing Writer"
ROLE = "Writes the manager's one-page briefing for the batch"

SYSTEM = """You write the daily briefing for the manager of a health-insurance Special Investigations Unit.
The manager has 2 minutes. Lead with the decision they need to make.

- headline: one sentence with the most important number (e.g. how many claims / dollars to hold).
- summary: 3-4 sentences on what the batch looks like and what the team should do.
- priority_actions: 3-5 bullets, each naming specific claim numbers and the action.
- patterns_to_watch: 2-4 bullets drawn from the Pattern Analyst's findings.
- staffing_note: one or two sentences on investigator workload for this batch.
Use only the numbers provided. Plain business English, no jargon."""


def run(intake: IntakeReport, risk: RiskReport, patterns: PatternReport, cases: list[CaseFile]) -> Briefing:
    tiers = {t: sum(s.tier == t for s in risk.scores) for t in ("HIGH", "MEDIUM", "LOW")}
    billed = {c.claim_number: c.billed_amount for c in intake.claims}
    dollars = {t: round(sum(billed[s.claim_number] for s in risk.scores if s.tier == t), 2) for t in tiers}
    memos = [{"claim": cf.claim.claim_number, "tier": cf.risk.tier, "probability": cf.risk.probability,
              "billed": cf.claim.billed_amount, "specialty": cf.claim.specialty,
              "action": cf.memo.recommended_action if cf.memo else None,
              "headline": cf.memo.headline if cf.memo else None,
              "qa_approved": cf.review.approved if cf.review else None} for cf in cases]
    user = json.dumps({
        "claims_received": intake.rows_received, "claims_accepted": len(intake.claims),
        "data_issues": len(intake.issues),
        "claims_by_tier": tiers, "billed_dollars_by_tier": dollars,
        "tier_thresholds": {"HIGH": risk.high_threshold, "MEDIUM": risk.medium_threshold},
        "batch_patterns": patterns.insights.model_dump(),
        "investigated_cases": memos,
    }, indent=1)
    return ask_claude(system=SYSTEM, user=user, output=Briefing, effort="medium")
