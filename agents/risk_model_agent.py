"""
Agent 2 - Risk Model Agent  (tool: the Gradient Boosting model from Project A)

INPUT : IntakeReport.claims
JOB   : score every claim with the trained model, convert the score to a real-world
        fraud probability, assign a HIGH / MEDIUM / LOW tier, and explain which of the
        claim's own values pushed the score up or down.
OUTPUT: RiskReport -> one RiskScore per claim

Runs in parallel with the Pattern Analyst (they don't depend on each other).
"""
from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from contracts import Claim, Driver, RiskReport, RiskScore  # noqa: E402
from setup_data import make_features, to_true_probability  # noqa: E402

NAME = "Risk Model Agent"
ROLE = "Scores each claim with the Project A Gradient Boosting model"
BUNDLE = joblib.load(ROOT / "data" / "fraud_model.pkl")
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
FACTORS = ["billing", "amount", "specialty", "age", "gender", "month", "distance"]


def _prob(raw: pd.DataFrame) -> np.ndarray:
    feats = make_features(raw, BUNDLE["spec_median"], BUNDLE["specialties"]).reindex(
        columns=BUNDLE["feature_columns"], fill_value=0)
    return to_true_probability(BUNDLE["model"].predict_proba(feats)[:, 1], BUNDLE["n_fraud"], BUNDLE["n_clean"])


def _tier(p: float) -> str:
    if p >= BUNDLE["high_threshold"]:
        return "HIGH"
    return "MEDIUM" if p >= BUNDLE["medium_threshold"] else "LOW"


def _what_if_rows(base: pd.Series, ref: pd.DataFrame) -> pd.DataFrame:
    """For each factor, copies of the claim with that factor swapped for typical values."""
    blocks = []
    for factor in FACTORS:
        b = pd.DataFrame([base] * len(ref)).reset_index(drop=True)
        if factor == "billing":      # keep billed $, give it a typical billed/allowed ratio
            b["allowed_amount"] = b["billed_amount"] / (ref["billed_amount"] / ref["allowed_amount"]).values
        elif factor == "amount":     # keep the ratio, use typical claim sizes
            ratio = base["billed_amount"] / base["allowed_amount"]
            b["billed_amount"] = ref["billed_amount"].values
            b["allowed_amount"] = b["billed_amount"] / ratio
        else:
            col = {"specialty": "specialty", "age": "member_age", "gender": "provider_gender",
                   "month": "month", "distance": "drive_distance"}[factor]
            b[col] = ref[col].values
        b["_factor"] = factor
        blocks.append(b)
    return pd.concat(blocks, ignore_index=True)


def _pretty(spec: str) -> str:
    return {"ENT": "ENT", "OB/GYN": "OB/GYN"}.get(spec, spec.title())


def _describe(factor: str, c: Claim) -> str:
    gap = c.billed_amount - c.allowed_amount
    mult = c.billed_amount / BUNDLE["spec_median"][c.specialty]
    return {
        "billing": (f"Billed ${abs(gap):,.2f} under allowed" if gap <= 0 else
                    f"Billed ${gap:,.2f} ({gap / c.allowed_amount:.1%}) over allowed"),
        "amount": f"${c.billed_amount:,.2f} = {mult:.1f}x a typical {_pretty(c.specialty)} claim",
        "specialty": _pretty(c.specialty),
        "age": f"Patient age {c.member_age:.0f}" + (" (minor)" if c.member_age < 18 else ""),
        "gender": f"Provider gender {c.provider_gender}",
        "month": f"Processed in {MONTHS[c.month - 1]}",
        "distance": f"Drive distance {c.drive_distance:.0f} mi",
    }[factor]


def run(claims: list[Claim]) -> RiskReport:
    if not claims:
        return RiskReport(model_name="Gradient Boosting", high_threshold=BUNDLE["high_threshold"],
                          medium_threshold=BUNDLE["medium_threshold"], scores=[])
    raw = pd.DataFrame([c.model_dump() for c in claims])
    probs = _prob(raw)

    ref = BUNDLE["reference"]
    what_if = pd.concat([_what_if_rows(raw.iloc[i], ref).assign(_claim=i) for i in range(len(raw))],
                        ignore_index=True)
    what_if["_p"] = _prob(what_if)
    swapped_mean = what_if.groupby(["_claim", "_factor"])["_p"].mean()

    scores = []
    for i, c in enumerate(claims):
        p = float(probs[i])
        impacts = {f: (p - swapped_mean[(i, f)]) * 100 for f in FACTORS}
        ranked = sorted(impacts.items(), key=lambda kv: kv[1], reverse=True)
        up = [Driver(factor=f, detail=_describe(f, c), impact_pts=round(v, 2)) for f, v in ranked if v > 0.1][:3]
        down = [Driver(factor=f, detail=_describe(f, c), impact_pts=round(v, 2))
                for f, v in reversed(ranked) if v < -0.1][:2]
        scores.append(RiskScore(claim_number=c.claim_number, probability=round(p, 4), tier=_tier(p),
                                drivers_up=up, drivers_down=down))
    return RiskReport(model_name="Gradient Boosting (Project A)", high_threshold=BUNDLE["high_threshold"],
                      medium_threshold=BUNDLE["medium_threshold"], scores=scores)
