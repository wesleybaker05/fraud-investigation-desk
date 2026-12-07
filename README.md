# 🕵️ Fraud Investigation Desk

A multi-agent AI product for a health insurer's Special Investigations Unit. Upload a batch of claims
(or pull one from the incoming queue) and six specialist agents triage it: they clean the data, score
every claim with our Project A fraud model, check it against known fraud patterns, write an
investigation memo for each priority claim, fact-check those memos, and write a one-page briefing.
The manager makes the final call on every case.

BNAN 420 · Fall 2026 · Project B. Built with Claude Code.

## The agents
| # | Agent | What it does | Built with |
|---|---|---|---|
| 1 | Intake Agent | Validates and cleans the batch, explains every fix/rejection | pandas rules |
| 2 | Risk Model Agent | Fraud probability, HIGH/MEDIUM/LOW tier, top reasons | Gradient Boosting (Project A) |
| 3 | Pattern Analyst | Red-flag rules with historical fraud rates + batch-wide patterns | rules + Claude |
| 4 | Case Investigator | Investigation memo: evidence, likely scheme, action, records to request | Claude |
| 5 | QA Reviewer | Fact-checks each memo, sends weak ones back | Claude |
| 6 | Briefing Writer | One-page manager briefing | Claude |

`orchestrator.py` runs 1 → (2 ∥ 3) → 4 ⇄ 5 per case (in parallel) → 6, validating each handoff.
See [ARCHITECTURE.md](ARCHITECTURE.md) and [SPEC.md](SPEC.md).

## Run it in Google Colab (easiest)
1. Open `Project_B_Fraud_Investigation_Desk.ipynb` in Colab.
2. Click the 🔑 **Secrets** icon in the left sidebar, add `ANTHROPIC_API_KEY` with your key, and switch
   on **Notebook access**.
3. **Runtime → Run all.** The last cell prints a public `https://….gradio.live` link to the app.

## Run it on your computer
```bash
git clone https://github.com/wesleybaker05/fraud-investigation-desk.git
cd fraud-investigation-desk
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env        # Windows: copy .env.example .env, then paste your Anthropic API key into .env
python setup_data.py        # downloads the claims file, trains the model, builds data/
python orchestrator.py      # optional: run the pipeline in the terminal
python app.py               # open http://127.0.0.1:7860
```

## Using the app
1. Pick **Incoming claims queue** (claims from Jul-Dec 2019 the model has never seen) or **Upload a file**
   (`data/sample_upload.csv` shows the columns).
2. Click an **Example batch** (or choose your own batch size and specialty), then **Run the agents**.
3. Watch each agent's status and handoff on the pipeline board.
4. Read the **Briefing**, the **Risk queue** (with a seaborn chart of every score against the cutoffs) and **Case files**, record your decision for each case in
   **Decide**, and download the report. **Outcome check** shows how the tiers matched real outcomes.

## Repo layout
```
fraud-investigation-desk/
├── Project_B_Fraud_Investigation_Desk.ipynb   # Colab notebook with the full build
├── app.py                  # Gradio interface
├── orchestrator.py         # runs the flow, validates handoffs, retries, failures
├── contracts.py            # Pydantic handoff contracts
├── llm.py                  # Claude client (structured outputs)
├── setup_data.py           # data download, cleaning, model training, reference stats
├── agents/
│   ├── intake_agent.py
│   ├── risk_model_agent.py
│   ├── pattern_analyst_agent.py
│   ├── case_investigator_agent.py
│   ├── qa_reviewer_agent.py
│   └── briefing_agent.py
├── data/                   # built by setup_data.py
├── README.md · SPEC.md · ARCHITECTURE.md
└── requirements.txt · .env.example · .gitignore
```

## Notes
- Model: `claude-opus-5-5` (set `CLAUDE_MODEL` to change it). A run of 40 claims with 6 deep
  investigations makes about 15-20 Claude calls.
- Requests opt into Anthropic's server-side fallback, so if a request is declined it is retried on a
  fallback model automatically.
- The agents never see fraud labels for the claims they triage; `answer_key.csv` is only used by the
  Outcome check tab.
- The API key lives in `.env` / Colab Secrets and is git-ignored. Never commit it.
