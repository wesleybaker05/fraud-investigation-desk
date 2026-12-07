"""
Agent 3 - Pattern Analyst  (tools: Project A red-flag rules + peer benchmarks; LLM: Claude)

INPUT : IntakeReport.claims
JOB   : 1) check every claim against the red-flag rules we found in Project A and look up
           how often each flag was fraud in the claims history;
        2) compare each claim to its specialty peers (billed/allowed ratio, size vs. norm);
        3) ask Claude to read the whole batch and describe patterns that span many claims
           (something a per-claim model can't see).
OUTPUT: PatternReport -> per-claim flags + batch statistics + batch insights

Runs in parallel with the Risk Model Agent.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from contracts import BatchInsights, Claim, ClaimFlags, PatternReport, RedFlag  # noqa: E402
from llm import ask_claude  # noqa: E402
from setup_data import red_flag_masks  # noqa: E402

NAME = "Pattern Analyst"
ROLE = "Checks claims against Project A red flags and finds batch-wide patterns"
REF = json.loads((ROOT / "data" / "reference_stats.json").read_text())

SYSTEM = """You are the Pattern Analyst on a health-insurance Special Investigations Unit (SIU) team.
You receive a batch of incoming claims that have already been checked against red-flag rules
learned from 3 years of historical claims. Your job is to look ACROSS the batch and report
patterns that no single-claim review would catch: concentrations by specialty, repeated billing
amounts, many claims billed exactly at the allowed amount, clusters of child patients, etc.

Rules:
- Only state facts you can see in the data provided. Cite claim numbers for each pattern.
- Historical fraud rates come from the reference statistics; quote them, don't invent new ones.
- Return 2-5 patterns, most important first. If the batch looks clean, say so plainly.
- watch_items are short, concrete things an investigator should keep an eye on next week."""


def _flags_for(df: pd.DataFrame) -> list[ClaimFlags]:
    masks = red_flag_masks(df, REF["spec_median"])
    out = []
    for i, row in df.reset_index(drop=True).iterrows():
        flags = [RedFlag(rule_id=k, description=REF["rules"][k]["text"],
                         historical_fraud_rate=round(REF["rules"][k]["fraud_rate"], 4),
                         mitigating=(k == "ABOVE_CEILING"))
                 for k, m in masks.items() if bool(m.iloc[i])]
        out.append(ClaimFlags(
            claim_number=int(row["claim_number"]),
            billed_to_allowed=round(row["billed_amount"] / row["allowed_amount"], 3),
            billed_vs_specialty=round(row["billed_amount"] / REF["spec_median"][row["specialty"]], 2),
            specialty_fraud_rate=round(REF["specialties"][row["specialty"]]["fraud_rate"], 4),
            flags=flags))
    return out


def run(claims: list[Claim]) -> PatternReport:
    df = pd.DataFrame([c.model_dump() for c in claims])
    claim_flags = _flags_for(df)

    ratio = df["billed_amount"] / df["allowed_amount"]
    stats = {
        "claims": len(df),
        "total_billed": round(float(df["billed_amount"].sum()), 2),
        "share_at_or_under_ceiling": round(float((ratio <= 1.02).mean()), 3),
        "history_share_at_or_under_ceiling": round(REF["rules"]["AT_CEILING"]["claims"] / REF["history_claims"], 3),
        "share_minor_patients": round(float((df["member_age"] < 18).mean()), 3),
        "share_high_risk_specialty": round(float(df["specialty"].isin(
            ["PHYSICAL THERAPY", "BEHAVIORAL HEALTH", "ENT", "ALLERGY/IMMUNOLOGY"]).mean()), 3),
        "claims_by_specialty": df["specialty"].value_counts().to_dict(),
        "repeated_billed_amounts": {f"{k:.2f}": int(v) for k, v in
                                    df["billed_amount"].round(2).value_counts().items() if v > 1},
        "history_overall_fraud_rate": round(REF["overall_fraud_rate"], 4),
    }

    # Compact table for Claude: only flagged claims (combo or 2+ risk flags) to keep the prompt small
    rows = []
    for c, f in zip(claims, claim_flags):
        risk_flags = [x.rule_id for x in f.flags if not x.mitigating and x.rule_id != "AT_CEILING"]
        if risk_flags:
            rows.append({"claim": c.claim_number, "specialty": c.specialty, "age": c.member_age,
                         "billed": c.billed_amount, "allowed": c.allowed_amount,
                         "billed_to_allowed": f.billed_to_allowed, "x_specialty_norm": f.billed_vs_specialty,
                         "month": c.month, "flags": risk_flags})
    rule_rates = {k: {"meaning": v["text"], "historical_fraud_rate": round(v["fraud_rate"], 3)}
                  for k, v in REF["rules"].items()}
    user = (f"Reference red-flag rules (from {REF['history_claims']:,} historical claims):\n"
            f"{json.dumps(rule_rates, indent=1)}\n\nBatch statistics:\n{json.dumps(stats, indent=1)}\n\n"
            f"Claims with at least one risk flag ({len(rows)} of {len(claims)}):\n{json.dumps(rows[:120])}")
    insights = ask_claude(system=SYSTEM, user=user, output=BatchInsights, effort="low")
    return PatternReport(claim_flags=claim_flags, batch_stats=stats, insights=insights)
