# SPEC: Fraud Investigation Desk

## The problem
A health insurer's Special Investigations Unit (SIU) gets thousands of claims a week and a handful of
investigators. Today a claim is either paid automatically or reviewed first-in-first-out. Our Project A
analysis showed fraud is concentrated in specific, explainable patterns (billing at or just under the
allowed amount, PT/Behavioral Health/ENT/Allergy, child patients, claims inflated vs. the specialty norm,
winter). The decision the SIU manager has to make every day is: **which claims do we hold, which do we
ask questions about, and which do we pay?** Answering that well means pulling together a model score,
rule checks, peer comparisons and a written rationale for every claim. That takes hours by hand.

## The user
An SIU manager or claims auditor. Not technical. Needs a prioritized list, a short memo per priority
claim, and a one-page briefing, and must keep the final decision.

## The 5 questions
1. **Raw material:** a batch of submitted claims (CSV/Excel upload, or the incoming queue).
2. **Before a human sees it:** validate and clean, score fraud risk, check red flags and peer norms,
   write a memo per priority claim, fact-check the memo.
3. **Where it ends up:** a ranked risk queue, case files, a manager briefing, a downloadable report.
4. **Distinct steps = agents:** Intake → (Risk Model ∥ Pattern Analyst) → Case Investigator ⇄ QA Reviewer → Briefing Writer.
5. **Human in the loop:** the manager approves or overrides every recommendation in the Decide tab
   before anything is acted on. The agents never deny or pay a claim themselves.

## Agents (one file each in `agents/`)
| # | Agent | Kind | Input | Output contract |
|---|---|---|---|---|
| 1 | Intake Agent | Python rules | raw rows | `IntakeReport` |
| 2 | Risk Model Agent | ML model (Gradient Boosting) | `Claim[]` | `RiskReport` |
| 3 | Pattern Analyst | rules + Claude | `Claim[]` | `PatternReport` |
| 4 | Case Investigator | Claude | `CaseFile` (+ QA feedback) | `CaseMemo` |
| 5 | QA Reviewer | Claude | `CaseFile` + `CaseMemo` | `ReviewVerdict` |
| 6 | Briefing Writer | Claude | all of the above | `Briefing` |

## Data
- **Real (course dataset):** `fraud_sim_data_v6 adj.xlsx`, 43,335 claims 2017-2019.
- Claims before **2019-07-01** are history: they train the model and set red-flag fraud rates.
- Claims from **2019-07-01** are the incoming queue. Their `isFraud` labels are stored separately
  (`answer_key.csv`) and only used for the Outcome check tab, never by the agents.
- `claim_disputed` is excluded (it is only known after an investigation, i.e. leakage).
