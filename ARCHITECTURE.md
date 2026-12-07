# Architecture: Fraud Investigation Desk

```mermaid
flowchart LR
    U[/"Claims batch<br/>CSV, Excel or incoming queue"/] --> A1
    subgraph ORCH["orchestrator.py: holds the plan, validates every handoff, retries, handles failures"]
      A1["1 · Intake Agent<br/><i>Python rules</i>"] -->|IntakeReport| P{{fan-out}}
      P --> A2["2 · Risk Model Agent<br/><i>Gradient Boosting</i>"]
      P --> A3["3 · Pattern Analyst<br/><i>Red-flag rules + Claude</i>"]
      A2 -->|RiskReport| R{{"Router: pick top HIGH/MEDIUM claims"}}
      A3 -->|PatternReport| R
      R -->|CaseFile, one per claim, in parallel| A4["4 · Case Investigator<br/><i>Claude</i>"]
      A4 -->|CaseMemo| A5["5 · QA Reviewer<br/><i>Claude</i>"]
      A5 -.->|"sent back with fixes (max 1)"| A4
      A5 -->|approved memos| A6["6 · Briefing Writer<br/><i>Claude</i>"]
    end
    A6 -->|Briefing| H(["🧑‍⚖️ Human decision<br/>approve / override in the app"])
    H --> O[/"Signed-off report (.md)"/]
```

| Agent | Why it exists | Receives | Hands off |
|---|---|---|---|
| **1 · Intake** | Bad rows (negative bills, impossible ages, unknown specialties) would break every agent after it. Same rules as Project A. | raw rows | `IntakeReport`: clean `Claim`s + data issues |
| **2 · Risk Model** | Ranks every claim with the Project A model (AUC ≈ 0.90) and explains each score by swapping one factor at a time. | `Claim[]` | `RiskReport`: probability, HIGH/MEDIUM/LOW, top drivers |
| **3 · Pattern Analyst** | The model scores claims one at a time; this agent applies the Project A red-flag rules with their historical fraud rates and has Claude look *across* the batch for patterns. | `Claim[]` | `PatternReport`: flags per claim + batch insights |
| **4 · Case Investigator** | Turns numbers into an investigation plan: evidence, likely scheme, action, records to request. | `CaseFile` (claim + score + flags) | `CaseMemo` |
| **5 · QA Reviewer** | LLM output can drift from the facts. A separate checker compares each memo to the case file and sends weak memos back. | `CaseFile` + `CaseMemo` | `ReviewVerdict` |
| **6 · Briefing Writer** | The manager needs one page, not 40 rows. | everything above | `Briefing` |

**Orchestration patterns used:** fan-out/fan-in (Agents 2 and 3 run at the same time), router (only
MEDIUM/HIGH claims go to investigation, highest first), parallel per-case work (4 threads), and a
checker loop (QA can send a memo back once). Every handoff is a Pydantic contract (`contracts.py`) and
the LLM agents use Claude structured outputs, so replies always match the contract.

**Failure handling:** each agent step is retried once; if the Pattern Analyst fails the run continues
with rule flags only; if one case fails the others still finish; if the Risk Model fails the run stops
with a clear message (nothing downstream is meaningful without scores).

**Swap test:** each agent is one file with its own prompt/tools and contract. You could replace
`risk_model_agent.py` with a different model, or point `case_investigator_agent.py` at another LLM,
without touching the other agents.
