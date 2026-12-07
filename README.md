# Fraud Investigation Desk

BNAN 420, Fall 2026, Project B

Team: Stafford, Baker, Morris, Hatch

## Project files

- Demo video: https://youtu.be/CwzWGxlXkB0
- Architecture diagram (1 page): [ARCHITECTURE.pdf](ARCHITECTURE.pdf), same thing in text form in [ARCHITECTURE.md](ARCHITECTURE.md)
- Agent specs: [SPEC.md](SPEC.md)
- Colab notebook: [Project_B_Fraud_Investigation_Desk.ipynb](Project_B_Fraud_Investigation_Desk.ipynb)
- Source code: [app.py](app.py), [orchestrator.py](orchestrator.py), [contracts.py](contracts.py), [llm.py](llm.py), [setup_data.py](setup_data.py) and the [agents](agents) folder
- Live app: run the Colab notebook (steps below) and the last cell prints a link. The link only works while the notebook is running.

For Project A we analyzed the healthcare claims fraud data and built a model that predicts fraud. For Project B we wanted to turn that into something an investigator at an insurance company could actually use. You give it a batch of claims, a set of agents works through them, and you get back a ranked list of risky claims, a write-up for the worst ones, and a short summary for the manager. A person still makes the final decision on every claim. We built it with Claude Code like the assignment asked.

## How it works

There are six agents and an orchestrator that passes work between them:

1. Intake agent: checks and cleans the claims using the same cleaning rules from Project A (negative bills get rejected, missing ages get filled with the specialty median, etc.)
2. Risk model agent: scores every claim with our Project A gradient boosting model and gives the top reasons for each score
3. Pattern analyst: checks each claim against the red flags we found in Project A (like billing right at the allowed amount, PT/behavioral health, child patients) and uses Claude to look for patterns across the whole batch
4. Case investigator: uses Claude to write an investigation memo for each high risk claim
5. QA reviewer: a second Claude call that checks each memo against the actual evidence and sends it back once if something is wrong
6. Briefing writer: writes a one page summary for the manager

Agents 2 and 3 run at the same time. Only the riskiest claims go to the investigator. Each handoff between agents is checked against a data format in `contracts.py`, and if a step fails it gets retried once. More detail is in [SPEC.md](SPEC.md).

To keep it honest we split the data by date. Claims before July 2019 train the model, and claims after that are the "incoming" claims the agents look at. The real fraud labels for those claims are only used on the Outcome check tab at the end, so you can see how the agents did.

## What you need

- An Anthropic API key (you can make one at console.anthropic.com under API Keys). The four Claude agents won't run without it.
- Internet access, since the setup downloads the claims data (the same `fraud_sim_data_v6 adj.xlsx` file from Project A) the first time it runs.
- For running locally: Python 3.10 or newer.

## Running it in Google Colab (easiest)

1. Open [`Project_B_Fraud_Investigation_Desk.ipynb`](Project_B_Fraud_Investigation_Desk.ipynb) in Colab (File > Open notebook > GitHub, then paste this repo's link).
2. Click the key icon on the left (Secrets), add a secret called `ANTHROPIC_API_KEY` with your Anthropic API key, and turn on Notebook access.
3. Runtime > Run all. It takes a few minutes. The last cell prints a link to the app that ends in `gradio.live`.

## Running it on your own computer

```bash
git clone https://github.com/wesleybaker05/fraud-investigation-desk.git
cd fraud-investigation-desk
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env        # Windows: copy .env.example .env, then paste your Anthropic API key into .env
python setup_data.py        # downloads the claims file, trains the model, builds data/
python orchestrator.py      # optional: runs the pipeline in the terminal
python app.py               # then open http://127.0.0.1:7860
```

## Using the app

Pick either the incoming claims queue (Jul-Dec 2019 claims the model never saw) or upload your own file (`data/sample_upload.csv` shows what columns it needs). The easiest way to start is clicking one of the example batches, then Run the agents. You can watch each agent work on the board at the top. After it finishes, the tabs show the briefing, the risk queue with a chart, the case files, a Decide tab where you approve or override each case and download a report, and the Outcome check.

## Files

- [`app.py`](app.py): the Gradio interface
- [`orchestrator.py`](orchestrator.py): runs the agents in order, checks handoffs, handles retries
- [`contracts.py`](contracts.py): the data formats agents hand to each other
- [`llm.py`](llm.py): the code that calls Claude
- [`setup_data.py`](setup_data.py): downloads the data, cleans it, trains the model
- [`agents/`](agents): one file per agent ([intake](agents/intake_agent.py), [risk model](agents/risk_model_agent.py), [pattern analyst](agents/pattern_analyst_agent.py), [case investigator](agents/case_investigator_agent.py), [QA reviewer](agents/qa_reviewer_agent.py), [briefing](agents/briefing_agent.py))
- [`ARCHITECTURE.pdf`](ARCHITECTURE.pdf) / [`ARCHITECTURE.md`](ARCHITECTURE.md): the one page architecture diagram
- [`requirements.txt`](requirements.txt): the Python packages it needs
- [`SPEC.md`](SPEC.md): what each agent takes in and hands off
- [`Project_B_Fraud_Investigation_Desk.ipynb`](Project_B_Fraud_Investigation_Desk.ipynb): the Colab notebook that builds and launches everything

## Notes

- It uses the `claude-opus-5-5` model (you can change it with the `CLAUDE_MODEL` environment variable). A run of 40 claims with 6 deep investigations makes about 15-20 Claude calls.
- Your API key goes in `.env` or Colab Secrets. `.env` is in `.gitignore` so it doesn't get uploaded.
