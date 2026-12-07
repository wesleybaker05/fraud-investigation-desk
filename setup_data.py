"""
setup_data.py - builds everything in data/ that the agents need.

Run once:  python setup_data.py

1. Downloads the BNAN 420 claims file (fraud_sim_data_v6 adj.xlsx) from Google Drive.
2. Cleans it with the same rules we used in Project A.
3. Splits it in time: claims processed before 2019-07-01 are "history" (used to train the
   model and learn the red-flag rates); claims from 2019-07-01 on are the "incoming queue"
   the agents work on. The agents never see the isFraud label of the queue.
4. Trains the Project A Gradient Boosting model on history and saves it with its thresholds.
5. Saves reference statistics (specialty medians, red-flag fraud rates) for the Pattern Analyst.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RAW_FILE = DATA / "fraud_sim_data_v6 adj.xlsx"
DRIVE_FILE_ID = "1xDrtDW7eHXjU6VbSk64ExupkmJKoZf2_"
CUTOFF = "2019-07-01"
RANDOM_STATE = 123

RAW_FEATURES = ["specialty", "billed_amount", "allowed_amount", "member_age",
                "provider_gender", "drive_distance", "month"]
HIGH_RISK_SPECIALTIES = ["PHYSICAL THERAPY", "BEHAVIORAL HEALTH", "ENT", "ALLERGY/IMMUNOLOGY"]


# ----------------------------------------------------------------------------- features
def make_features(raw_df: pd.DataFrame, spec_median: dict, specialties: list[str]) -> pd.DataFrame:
    """Project A feature recipe (identical for training, the agents and the app)."""
    f = raw_df[RAW_FEATURES].copy()
    f["billed_to_allowed"] = f["billed_amount"] / f["allowed_amount"]
    f["billed_minus_allowed"] = f["billed_amount"] - f["allowed_amount"]
    f["billed_vs_specialty"] = f["billed_amount"] / f["specialty"].map(spec_median)
    f["log_billed"] = np.log1p(f["billed_amount"].clip(lower=0))
    f["provider_male"] = (f["provider_gender"] == "M").astype(int)
    f = f.drop(columns=["provider_gender"])
    f["specialty"] = pd.Categorical(f["specialty"], categories=specialties)
    return pd.get_dummies(f, columns=["specialty"], dtype=int)


# ----------------------------------------------------------------------------- red-flag rules
def red_flag_masks(df: pd.DataFrame, spec_median: dict) -> dict[str, pd.Series]:
    """The Project A findings, written as rules. Each returns a True/False column."""
    ratio = df["billed_amount"] / df["allowed_amount"]
    vs_spec = df["billed_amount"] / df["specialty"].map(spec_median)
    hi_spec = df["specialty"].isin(HIGH_RISK_SPECIALTIES)
    pt_bh = df["specialty"].isin(["PHYSICAL THERAPY", "BEHAVIORAL HEALTH"])
    ent_all = df["specialty"].isin(["ENT", "ALLERGY/IMMUNOLOGY"])
    minor = df["member_age"] < 18
    child = df["member_age"] <= 12
    at_ceiling = ratio <= 1.02
    return {
        "AT_CEILING": at_ceiling,
        "ABOVE_CEILING": ~at_ceiling,
        "HIGH_RISK_SPECIALTY": hi_spec,
        "CHILD_PATIENT": child,
        "INFLATED_VS_SPECIALTY": (vs_spec >= 3) & at_ceiling,
        "WINTER": df["month"].isin([12, 1, 2]),
        "PT_BH_MINOR_AT_CEILING": pt_bh & minor & at_ceiling,
        "ENT_ALLERGY_CHILD_AT_CEILING": ent_all & child & at_ceiling,
        "HIGH_RISK_INFLATED_AT_CEILING": hi_spec & (vs_spec >= 3) & at_ceiling,
    }


RULE_TEXT = {
    "AT_CEILING": "Billed at or under 1.02x the plan's allowed amount (where fraud lives)",
    "ABOVE_CEILING": "Billed more than 2% above the allowed amount (fraud almost never does this)",
    "HIGH_RISK_SPECIALTY": "High-risk specialty (PT, Behavioral Health, ENT, Allergy/Immunology)",
    "CHILD_PATIENT": "Child patient (age 12 or under)",
    "INFLATED_VS_SPECIALTY": "Billed 3x+ a typical claim for the specialty while still at/under allowed",
    "WINTER": "Processed in Dec-Feb (seasonal fraud spike)",
    "PT_BH_MINOR_AT_CEILING": "PT or Behavioral Health + minor patient + billed at/under allowed",
    "ENT_ALLERGY_CHILD_AT_CEILING": "ENT or Allergy + child patient + billed at/under allowed",
    "HIGH_RISK_INFLATED_AT_CEILING": "High-risk specialty + 3x specialty norm + at/under allowed",
}


# ----------------------------------------------------------------------------- pipeline
def download() -> None:
    if RAW_FILE.exists():
        return
    DATA.mkdir(exist_ok=True)
    print("Downloading the claims file from Google Drive ...")
    subprocess.run([sys.executable, "-m", "gdown", DRIVE_FILE_ID, "-O", str(RAW_FILE)], check=True)


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Project A Phase 1 cleaning rules."""
    df = raw[["claim_number", "process_date", "specialty", "billed_amount", "allowed_amount",
              "drive_distance", "provider_gender", "member_age", "isFraud"]].copy()
    df = df[(df["billed_amount"] > 0) & (df["allowed_amount"] > 0)].copy()
    df.loc[df["member_age"] > 100, "member_age"] = np.nan
    df["member_age"] = df["member_age"].fillna(df.groupby("specialty")["member_age"].transform("median"))
    df["process_date"] = pd.to_datetime(df["process_date"])
    df["month"] = df["process_date"].dt.month
    return df


def to_true_probability(score, n_fraud, n_clean):
    s = np.clip(score, 1e-6, 1 - 1e-6)
    odds = s / (1 - s) * (n_fraud / n_clean)
    return odds / (1 + odds)


def main() -> None:
    download()
    raw = pd.read_excel(RAW_FILE)
    df = clean(raw)
    history = df[df["process_date"] < CUTOFF].copy()
    queue = df[df["process_date"] >= CUTOFF].copy()
    print(f"History: {len(history):,} claims (fraud {history.isFraud.mean():.2%}) | "
          f"Incoming queue: {len(queue):,} claims")

    # --- model (Project A recipe), trained on history only
    tr, va = train_test_split(history, test_size=0.25, stratify=history["isFraud"], random_state=RANDOM_STATE)
    specialties = sorted(df["specialty"].unique())
    spec_median = tr.groupby("specialty")["billed_amount"].median().to_dict()
    X_tr, X_va = make_features(tr, spec_median, specialties), make_features(va, spec_median, specialties)
    model = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, class_weight="balanced",
                                           random_state=RANDOM_STATE)
    model.fit(X_tr, tr["isFraud"])
    n_fraud, n_clean = int(tr["isFraud"].sum()), int((1 - tr["isFraud"]).sum())
    prob = to_true_probability(model.predict_proba(X_va)[:, 1], n_fraud, n_clean)
    p, r, t = precision_recall_curve(va["isFraud"], prob)
    f1 = 2 * p * r / (p + r + 1e-9)
    high_t = float(t[np.argmax(f1[:-1])])
    medium_t = float(t[np.where(r[:-1] >= 0.80)[0][-1]])
    auc, pr_auc = roc_auc_score(va["isFraud"], prob), average_precision_score(va["isFraud"], prob)
    print(f"Validation AUC {auc:.3f} | PR-AUC {pr_auc:.3f} | HIGH >= {high_t:.1%} | MEDIUM >= {medium_t:.1%}")

    reference = tr[RAW_FEATURES].sample(150, random_state=RANDOM_STATE).reset_index(drop=True)
    joblib.dump({"model": model, "feature_columns": list(X_tr.columns), "spec_median": spec_median,
                 "specialties": specialties, "n_fraud": n_fraud, "n_clean": n_clean,
                 "high_threshold": high_t, "medium_threshold": medium_t, "reference": reference,
                 "metrics": {"auc": auc, "pr_auc": pr_auc, "trained_on": len(tr), "cutoff": CUTOFF}},
                DATA / "fraud_model.pkl")

    # --- reference statistics for the Pattern Analyst (learned from history only)
    masks = red_flag_masks(history, spec_median)
    rules = {k: {"text": RULE_TEXT[k], "claims": int(m.sum()),
                 "fraud_rate": float(history.loc[m, "isFraud"].mean()) if m.sum() else 0.0}
             for k, m in masks.items()}
    spec_stats = history.groupby("specialty").agg(claims=("isFraud", "size"), fraud_rate=("isFraud", "mean"),
                                                  median_billed=("billed_amount", "median"),
                                                  median_age=("member_age", "median")).reset_index()
    ref = {"overall_fraud_rate": float(history["isFraud"].mean()), "history_claims": len(history),
           "cutoff": CUTOFF, "rules": rules,
           "specialties": spec_stats.set_index("specialty").to_dict(orient="index"),
           "spec_median": spec_median}
    (DATA / "reference_stats.json").write_text(json.dumps(ref, indent=2))

    # --- the incoming queue: labels split off into a separate answer key
    cols = ["claim_number", "process_date", "specialty", "billed_amount", "allowed_amount",
            "drive_distance", "provider_gender", "member_age"]
    q = queue[cols].copy()
    q["process_date"] = q["process_date"].dt.strftime("%Y-%m-%d")
    q.to_csv(DATA / "incoming_claims.csv", index=False)
    queue[["claim_number", "isFraud"]].to_csv(DATA / "answer_key.csv", index=False)
    q.head(25).to_csv(DATA / "sample_upload.csv", index=False)
    print("Saved data/fraud_model.pkl, data/reference_stats.json, data/incoming_claims.csv, "
          "data/answer_key.csv, data/sample_upload.csv")


if __name__ == "__main__":
    os.chdir(ROOT)
    main()
