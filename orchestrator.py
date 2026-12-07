"""
orchestrator.py - the manager. Holds the plan, moves the work, handles failures.

Plan:   1 Intake  ->  (2 Risk Model  ||  3 Pattern Analyst)  ->  pick cases
        ->  for each case in parallel: 4 Investigator -> 5 QA Reviewer (sends back once if weak)
        ->  6 Briefing Writer  ->  human approval in the app

Every handoff is validated against its contract in contracts.py before it moves on.
Run from the terminal:   python orchestrator.py --batch 40 --cases 5
"""
from __future__ import annotations

import argparse
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Iterator

import pandas as pd
from pydantic import BaseModel, ValidationError

from agents import (briefing_agent, case_investigator_agent, intake_agent, pattern_analyst_agent,
                    qa_reviewer_agent, risk_model_agent)
from contracts import (BatchInsights, Briefing, CaseFile, CaseMemo, IntakeReport, PatternReport,
                       ReviewVerdict, RiskReport, RunResult)
from llm import AgentError, client

AGENTS = [intake_agent, risk_model_agent, pattern_analyst_agent, case_investigator_agent,
          qa_reviewer_agent, briefing_agent]
MAX_REVISIONS = 1


class PipelineError(RuntimeError):
    pass


def validate(contract: type[BaseModel], obj: BaseModel) -> BaseModel:
    """Re-validate a handoff against its contract (catches agents that build bad objects)."""
    return contract.model_validate(obj.model_dump())


def _call(agent, fn, *args, retries: int = 1, **kwargs):
    """Run one agent step; retry once on a failed/invalid handoff."""
    last = None
    for _ in range(retries + 1):
        try:
            return fn(*args, **kwargs)
        except (AgentError, ValidationError) as e:
            last = e
    raise AgentError(f"{agent.NAME} failed: {last}")


def _event(agent, status, msg, t0=None, handoff=None, case=None):
    return {"agent": agent.NAME, "status": status, "message": msg, "case": case,
            "seconds": round(time.time() - t0, 1) if t0 else None, "handoff": handoff, "time": time.time()}


def _investigate(case: CaseFile) -> tuple[CaseFile, list[dict]]:
    """Investigator -> Reviewer loop for one case (the checker can send work back)."""
    events, memo, feedback = [], None, None
    for attempt in range(MAX_REVISIONS + 1):
        t0 = time.time()
        memo = validate(CaseMemo, _call(case_investigator_agent, case_investigator_agent.run, case, feedback, memo))
        events.append(_event(case_investigator_agent, "done",
                             ("Revised memo" if attempt else "Memo drafted") + f": {memo.recommended_action}",
                             t0, memo.model_dump(), case.claim.claim_number))
        t0 = time.time()
        review = validate(ReviewVerdict, _call(qa_reviewer_agent, qa_reviewer_agent.run, case, memo))
        status = "done" if review.approved else "sent_back"
        msg = "Approved" if review.approved else f"Sent back: {'; '.join(review.issues)[:160]}"
        events.append(_event(qa_reviewer_agent, status, msg, t0, review.model_dump(), case.claim.claim_number))
        case.memo, case.review, case.revisions = memo, review, attempt
        if review.approved:
            break
        feedback = review.revision_instructions + "\n- " + "\n- ".join(review.issues)
    return case, events


def stream_pipeline(raw: pd.DataFrame, max_cases: int = 6) -> Iterator[tuple[str, object]]:
    """Yields ("event", dict) as agents work, then ("result", RunResult)."""
    trace: list[dict] = []

    def emit(e):
        trace.append(e)
        return ("event", e)

    try:
        client()  # fail fast if the API key is missing, before any agent runs
    except AgentError as e:
        raise PipelineError(str(e)) from e

    # ---- 1. Intake -----------------------------------------------------------------
    t0 = time.time()
    yield emit(_event(intake_agent, "running", f"Checking {len(raw)} rows"))
    try:
        intake = validate(IntakeReport, intake_agent.run(raw))
    except ValueError as e:
        yield emit(_event(intake_agent, "error", str(e), t0))
        raise PipelineError(str(e)) from e
    fixed = sum(i.action == "fixed" for i in intake.issues)
    rejected = sum(i.action == "rejected" for i in intake.issues)
    yield emit(_event(intake_agent, "done", f"{len(intake.claims)} claims accepted, {fixed} fixed, {rejected} rejected",
                      t0, {"claims": len(intake.claims), "issues": [i.model_dump() for i in intake.issues[:20]]}))
    if not intake.claims:
        raise PipelineError("No valid claims in the batch. See the Intake Agent's issues.")

    # ---- 2 || 3. Risk Model and Pattern Analyst in parallel ----------------------------
    yield emit(_event(risk_model_agent, "running", "Scoring claims with the Gradient Boosting model"))
    yield emit(_event(pattern_analyst_agent, "running", "Checking red flags and reading the batch"))
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = {pool.submit(risk_model_agent.run, intake.claims): risk_model_agent,
                   pool.submit(_call, pattern_analyst_agent, pattern_analyst_agent.run, intake.claims): pattern_analyst_agent}
        risk = patterns = None
        for fut in as_completed(futures):
            agent = futures[fut]
            try:
                out = fut.result()
            except Exception as e:  # noqa: BLE001 - shown to the user, pipeline decides what to do
                yield emit(_event(agent, "error", str(e), t0))
                if agent is risk_model_agent:
                    raise PipelineError(f"Risk Model Agent failed: {e}") from e
                # Pattern Analyst is not critical: keep the rule flags, note the missing insights
                flags = pattern_analyst_agent._flags_for(pd.DataFrame([c.model_dump() for c in intake.claims]))
                out = PatternReport(claim_flags=flags, batch_stats={}, insights=BatchInsights(
                    headline="Batch pattern analysis was unavailable for this run.", patterns=[],
                    watch_items=[]))
            if agent is risk_model_agent:
                risk = validate(RiskReport, out)
                n = {t: sum(s.tier == t for s in risk.scores) for t in ("HIGH", "MEDIUM", "LOW")}
                yield emit(_event(agent, "done", f"HIGH {n['HIGH']} · MEDIUM {n['MEDIUM']} · LOW {n['LOW']}", t0,
                                  {"scores": [s.model_dump() for s in risk.scores[:10]]}))
            else:
                patterns = validate(PatternReport, out)
                yield emit(_event(agent, "done", patterns.insights.headline, t0, patterns.insights.model_dump()))

    if {s.claim_number for s in risk.scores} != {c.claim_number for c in intake.claims}:
        raise PipelineError("Handoff mismatch: Risk Model did not score every claim.")

    # ---- route: choose which claims get a full investigation ------------------------
    claims = {c.claim_number: c for c in intake.claims}
    flags = {f.claim_number: f for f in patterns.claim_flags}
    ranked = sorted((s for s in risk.scores if s.tier != "LOW"),
                    key=lambda s: (s.tier != "HIGH", -s.probability))[:max_cases]
    cases = [CaseFile(claim=claims[s.claim_number], risk=s, flags=flags[s.claim_number]) for s in ranked]

    # ---- 4 -> 5. Investigator and QA Reviewer, one thread per case --------------------
    if cases:
        yield emit(_event(case_investigator_agent, "running", f"Investigating {len(cases)} priority claims"))
        yield emit(_event(qa_reviewer_agent, "running", "Waiting for memos to review"))
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = {pool.submit(_investigate, c): c for c in cases}
            for fut in as_completed(futures):
                try:
                    _, events = fut.result()
                    for e in events:
                        yield emit(e)
                except Exception as e:  # noqa: BLE001
                    yield emit(_event(case_investigator_agent, "error", str(e), None, None,
                                      futures[fut].claim.claim_number))
        approved = sum(1 for c in cases if c.review and c.review.approved)
        revised = sum(c.revisions for c in cases)
        yield emit(_event(case_investigator_agent, "complete", f"{sum(c.memo is not None for c in cases)} memos written"))
        yield emit(_event(qa_reviewer_agent, "complete", f"{approved} approved, {revised} sent back and revised"))

    # ---- 6. Briefing ------------------------------------------------------------------
    t0 = time.time()
    yield emit(_event(briefing_agent, "running", "Writing the manager briefing"))
    briefing = None
    try:
        briefing = validate(Briefing, _call(briefing_agent, briefing_agent.run, intake, risk, patterns, cases))
        yield emit(_event(briefing_agent, "done", briefing.headline, t0, briefing.model_dump()))
    except Exception as e:  # noqa: BLE001
        yield emit(_event(briefing_agent, "error", str(e), t0))

    yield ("result", RunResult(intake=intake, risk=risk, patterns=patterns, cases=cases,
                               briefing=briefing, trace=trace))


def run_pipeline(raw: pd.DataFrame, max_cases: int = 6, verbose: bool = True) -> RunResult:
    for kind, payload in stream_pipeline(raw, max_cases):
        if kind == "event" and verbose:
            e = payload
            who = f"{e['agent']}" + (f" [claim {e['case']}]" if e.get("case") else "")
            secs = f" ({e['seconds']}s)" if e.get("seconds") is not None else ""
            print(f"{e['status'].upper():>9} | {who:<38} | {e['message']}{secs}")
        elif kind == "result":
            return payload
    raise PipelineError("Pipeline ended without a result")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Run the Fraud Investigation Desk pipeline in the terminal")
    ap.add_argument("--batch", type=int, default=40, help="claims to pull from the incoming queue")
    ap.add_argument("--cases", type=int, default=5, help="max claims to investigate in depth")
    ap.add_argument("--file", help="CSV/Excel of claims instead of the incoming queue")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    if a.file:
        raw = pd.read_excel(a.file) if a.file.endswith(("xlsx", "xls")) else pd.read_csv(a.file)
    else:
        raw = pd.read_csv("data/incoming_claims.csv").sample(a.batch, random_state=a.seed)
    try:
        res = run_pipeline(raw, a.cases)
    except PipelineError as err:
        raise SystemExit(f"Pipeline stopped: {err}")
    if res.briefing:
        print("\n=== BRIEFING ===\n" + res.briefing.headline + "\n" + res.briefing.summary)
        for p in res.briefing.priority_actions:
            print(" -", p)
