"""
contracts.py - the handoff contracts between agents.

Every agent returns one of these Pydantic models. The orchestrator validates each handoff
against its contract before passing it on, so if something breaks you can see exactly which
agent produced bad output.
"""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

Tier = Literal["HIGH", "MEDIUM", "LOW"]


# ---------------------------------------------------------------- Agent 1: Intake
class Claim(BaseModel):
    claim_number: int
    process_date: str
    month: int = Field(ge=1, le=12)
    specialty: str
    billed_amount: float = Field(gt=0)
    allowed_amount: float = Field(gt=0)
    drive_distance: float = Field(ge=0)
    provider_gender: Literal["F", "M"]
    member_age: float = Field(ge=0, le=110)
    age_imputed: bool = False


class DataIssue(BaseModel):
    row: int
    claim_number: Optional[int] = None
    problem: str
    action: Literal["rejected", "fixed"]


class IntakeReport(BaseModel):
    rows_received: int
    claims: list[Claim]
    issues: list[DataIssue]


# ---------------------------------------------------------------- Agent 2: Risk Model
class Driver(BaseModel):
    factor: str
    detail: str
    impact_pts: float  # change in fraud probability, percentage points


class RiskScore(BaseModel):
    claim_number: int
    probability: float = Field(ge=0, le=1)
    tier: Tier
    drivers_up: list[Driver]
    drivers_down: list[Driver]


class RiskReport(BaseModel):
    model_name: str
    high_threshold: float
    medium_threshold: float
    scores: list[RiskScore]


# ---------------------------------------------------------------- Agent 3: Pattern Analyst
class RedFlag(BaseModel):
    rule_id: str
    description: str
    historical_fraud_rate: float
    mitigating: bool = False


class ClaimFlags(BaseModel):
    claim_number: int
    billed_to_allowed: float
    billed_vs_specialty: float
    specialty_fraud_rate: float
    flags: list[RedFlag]


class BatchPattern(BaseModel):          # written by Claude
    title: str
    evidence: str
    claim_numbers: list[int]


class BatchInsights(BaseModel):         # written by Claude
    headline: str
    patterns: list[BatchPattern]
    watch_items: list[str]


class PatternReport(BaseModel):
    claim_flags: list[ClaimFlags]
    batch_stats: dict
    insights: BatchInsights


# ---------------------------------------------------------------- Agent 4: Case Investigator
class CaseMemo(BaseModel):              # written by Claude
    claim_number: int
    headline: str = Field(description="One sentence: why this claim is (or isn't) suspicious")
    evidence: list[str] = Field(description="Facts from the case file only, each one checkable")
    fraud_scheme_hypothesis: str
    recommended_action: Literal["HOLD_AND_INVESTIGATE", "REQUEST_RECORDS", "PAY_AND_MONITOR"]
    records_to_request: list[str]
    questions_for_provider: list[str]
    confidence: Literal["low", "medium", "high"]


# ---------------------------------------------------------------- Agent 5: QA Reviewer
class ReviewVerdict(BaseModel):         # written by Claude
    claim_number: int
    approved: bool
    issues: list[str] = Field(description="Each statement in the memo not supported by the case file, or an action that doesn't fit the risk tier")
    revision_instructions: str


# ---------------------------------------------------------------- Agent 6: Briefing Writer
class Briefing(BaseModel):              # written by Claude
    headline: str
    summary: str
    priority_actions: list[str]
    patterns_to_watch: list[str]
    staffing_note: str


# ---------------------------------------------------------------- orchestrator output
class CaseFile(BaseModel):
    claim: Claim
    risk: RiskScore
    flags: ClaimFlags
    memo: Optional[CaseMemo] = None
    review: Optional[ReviewVerdict] = None
    revisions: int = 0


class RunResult(BaseModel):
    intake: IntakeReport
    risk: RiskReport
    patterns: PatternReport
    cases: list[CaseFile]
    briefing: Optional[Briefing] = None
    trace: list[dict]


def case_file_json(case: CaseFile) -> str:
    """The evidence packet the Investigator and the Reviewer both read (and nothing else)."""
    import json
    c, r, f = case.claim, case.risk, case.flags
    return json.dumps({
        "claim": c.model_dump(),
        "model_risk": {"fraud_probability": r.probability, "tier": r.tier,
                       "raises_risk": [d.model_dump() for d in r.drivers_up],
                       "lowers_risk": [d.model_dump() for d in r.drivers_down]},
        "peer_comparison": {"billed_to_allowed": f.billed_to_allowed,
                            "billed_vs_specialty_median": f.billed_vs_specialty,
                            "specialty_historical_fraud_rate": f.specialty_fraud_rate},
        "red_flags": [x.model_dump() for x in f.flags],
    }, indent=1)
