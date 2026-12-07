# Fraud Investigation Desk

BNAN 420, Fall 2026, Project B  
Team: Stafford, Baker, Morris, Hatch  

**Live app:** https://huggingface.co/spaces/wcbaker555/fraud-investigation-desk  
**Demo video:** https://youtu.be/CwzWGxlXkB0  
**Architecture (1 page):** [ARCHITECTURE.pdf](ARCHITECTURE.pdf) (text version: [ARCHITECTURE.md](ARCHITECTURE.md))  
**Agent specs:** [SPEC.md](SPEC.md)

## Overview

In Project A we analyzed healthcare claims data and built a model that predicts which claims are fraudulent. Project B turns that model into a tool a claims investigator could actually use. You give it a batch of claims, six agents work through them, and you get back a ranked risk queue, an investigation memo for each of the riskiest claims, and a one page briefing for the manager. The final decision on every claim stays with a person.

## How it works

An orchestrator passes work between six agents:

1. **Intake:** validates and cleans the claims using the Project A cleaning rules (negative bills are rejected, missing ages get the specialty median, and so on).
2. **Risk Model:** scores every claim with our Project A gradient boosting model (AUC 0.90) and lists the top reasons behind each score.
3. **Pattern Analyst:** checks each claim against the red flags we found in Project A, such as billing right at the allowed amount, physical therapy and behavioral health claims, and child patients. It also uses Claude to look for patterns across the whole batch.
4. **Case Investigator:** uses Claude to write an investigation memo for each high risk claim.
5. **QA Reviewer:** a separate Claude call that checks each memo against the evidence and sends it back once for revision if something doesn't hold up.
6. **Briefing Writer:** summarizes the batch for the manager.

The Risk Model and Pattern Analyst run in parallel, and only the riskiest claims go on to the investigator. Every handoff is validated against a data contract in `contracts.py`, and a failed step is retried once.

To keep the evaluation fair, we split the data by date. Claims before July 2019 train the model, and claims from July to December 2019 are the incoming queue the agents work on. The real fraud labels for that queue are only used on the Outcome check tab, which shows how well the agents' calls matched what actually happened.

## Using the app

Open the [live app](https://huggingface.co/spaces/wcbaker555/fraud-investigation-desk) (no setup or API key needed), click one of the example batches, and press **Run the agents**. A run takes about a minute, and you can watch each agent hand off to the next. When it finishes, the tabs show:

- **Briefing:** the manager summary
- **Risk queue:** every claim ranked by risk, with a chart
- **Case files:** the investigation memos and QA results
- **Decide:** approve or override each recommendation and download a report
- **Data issues:** anything the Intake agent flagged
- **Outcome check:** the agents' calls compared with the real fraud labels
- **Handoffs (JSON):** the raw data each agent passed to the next

You can also upload your own claims file. `data/sample_upload.csv` shows the columns it needs.

## Running it yourself (optional)

The live app above needs no setup. To run a separate copy, you need your own Anthropic API key (from console.anthropic.com).

- **Google Colab:** open [`Project_B_Fraud_Investigation_Desk.ipynb`](Project_B_Fraud_Investigation_Desk.ipynb), add the key under Secrets as `ANTHROPIC_API_KEY`, and run all cells. The last cell prints a temporary link to the app.
- **Locally (Python 3.10+):** install `requirements.txt`, put the key in `.env` (see `.env.example`), then run `python setup_data.py` followed by `python app.py`.

## Files

- [`app.py`](app.py): Gradio interface
- [`orchestrator.py`](orchestrator.py): runs the agents, validates handoffs, handles retries
- [`contracts.py`](contracts.py): data contracts between agents
- [`llm.py`](llm.py): Claude API calls
- [`setup_data.py`](setup_data.py): downloads and cleans the data, trains the model
- [`agents/`](agents): one file per agent ([intake](agents/intake_agent.py), [risk model](agents/risk_model_agent.py), [pattern analyst](agents/pattern_analyst_agent.py), [case investigator](agents/case_investigator_agent.py), [QA reviewer](agents/qa_reviewer_agent.py), [briefing](agents/briefing_agent.py))
- [`Project_B_Fraud_Investigation_Desk.ipynb`](Project_B_Fraud_Investigation_Desk.ipynb): Colab notebook that builds and launches everything
- [`requirements.txt`](requirements.txt): Python dependencies



## Notes

- The agents use the `claude-opus-5-5` model. A batch of 40 claims with 6 investigations makes about 15 to 20 Claude calls.
- The API key is stored in Colab Secrets, `.env`, or the Hugging Face Space secrets and is never committed to this repository.

## AI use

As the assignment required, this project was developed with Claude Code. It was used to help write and debug code and to help deploy the application.

Anthropic. (2026). *Claude Code* (Claude Opus 5.5) [AI coding assistant]. https://claude.com/claude-code
