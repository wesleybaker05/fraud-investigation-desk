"""
app.py - the Fraud Investigation Desk interface (Gradio).

Run:  python app.py            (local)
      python app.py --share    (public link, e.g. from Colab)
"""
from __future__ import annotations

import argparse
import html
import json
import tempfile
import time
from datetime import datetime
from pathlib import Path

import gradio as gr
import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mtick  # noqa: E402
import seaborn as sns  # noqa: E402

import orchestrator
from agents import (briefing_agent, case_investigator_agent, intake_agent, pattern_analyst_agent,
                    qa_reviewer_agent, risk_model_agent)
from llm import MODEL, USAGE

ROOT = Path(__file__).resolve().parent
QUEUE = pd.read_csv(ROOT / "data" / "incoming_claims.csv")
ANSWERS = pd.read_csv(ROOT / "data" / "answer_key.csv").set_index("claim_number")["isFraud"]
REF = json.loads((ROOT / "data" / "reference_stats.json").read_text())
METRICS = risk_model_agent.BUNDLE["metrics"]
SPECIALTY_CHOICES = ["All specialties"] + sorted(REF["specialties"])

STEPS = [  # (agent module, short label, icon, kind)
    (intake_agent, "Intake", "📥", "Python rules"),
    (risk_model_agent, "Risk Model", "📈", "ML model"),
    (pattern_analyst_agent, "Pattern Analyst", "🔎", "Rules + Claude"),
    (case_investigator_agent, "Case Investigator", "🕵️", "Claude"),
    (qa_reviewer_agent, "QA Reviewer", "✅", "Claude"),
    (briefing_agent, "Briefing Writer", "📝", "Claude"),
]
ACTION_LABEL = {"HOLD_AND_INVESTIGATE": "Hold & investigate", "REQUEST_RECORDS": "Request records",
                "PAY_AND_MONITOR": "Pay & monitor"}
e = html.escape

# Same plotting style and colors as Project A (Reproduction 10 style, FRAUD red / CLEAN grey)
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["axes.titleweight"] = "bold"
TIER_COLORS = {"HIGH": "#C0392B", "MEDIUM": "#E59866", "LOW": "#8C99A6"}
EXAMPLES = [  # source, claims, specialty, deep investigations, batch number
    ["Incoming claims queue", 40, "All specialties", 6, 7],
    ["Incoming claims queue", 120, "All specialties", 8, 11],
    ["Incoming claims queue", 60, "PHYSICAL THERAPY", 6, 3],
    ["Incoming claims queue", 60, "BEHAVIORAL HEALTH", 6, 5],
]


def pretty(spec: str) -> str:
    return {"ENT": "ENT", "OB/GYN": "OB/GYN"}.get(spec, spec.title())


# =============================================================================== HTML pieces
def hero() -> str:
    return f"""
<div class="hero">
  <div>
    <div class="eyebrow">BNAN 420 · Project B · Multi-agent AI</div>
    <h1>Fraud Investigation Desk</h1>
    <p>Six specialist agents triage a batch of healthcare claims, score them, check them against known
    fraud patterns, write investigation memos, fact-check those memos, and brief the manager.
    You make the final call.</p>
  </div>
  <div class="hero-stats">
    <div><b>{REF['history_claims']:,}</b><span>historical claims learned from</span></div>
    <div><b>{METRICS['auc']:.2f}</b><span>model AUC (1.0 = perfect)</span></div>
    <div><b>{len(QUEUE):,}</b><span>claims in the incoming queue</span></div>
  </div>
</div>"""


def board(state: dict, log: list[dict]) -> str:
    def card(i):
        mod, label, icon, kind = STEPS[i]
        s = state.get(mod.NAME, {"status": "waiting", "message": "Waiting"})
        secs = f"<span class='secs'>{s['seconds']}s</span>" if s.get("seconds") else ""
        return (f"<div class='agent {s['status']}'><div class='agent-top'><span class='icon'>{icon}</span>"
                f"<div><div class='agent-name'>{i + 1} · {label}</div><div class='agent-kind'>{kind}</div></div>"
                f"</div><span class='pill {s['status']}'>{s['status'].replace('_', ' ')}</span>"
                f"<div class='agent-msg'>{e(str(s['message']))[:180]}</div>{secs}</div>")

    flow = (f"<div class='flow'>{card(0)}<div class='arrow'>→</div>"
            f"<div class='parallel'><div class='par-label'>in parallel</div>{card(1)}{card(2)}</div>"
            f"<div class='arrow'>→</div><div class='parallel'><div class='par-label'>per case · checker loop ↺</div>"
            f"{card(3)}{card(4)}</div><div class='arrow'>→</div>{card(5)}</div>"
            f"<div class='human-gate'>→ 🧑‍⚖️ <b>You</b> make the final call: approve or override each "
            f"recommendation in the <b>Decide</b> tab.</div>")
    rows = "".join(
        f"<div class='log-row {x['status']}'><span class='t'>{datetime.fromtimestamp(x['time']).strftime('%H:%M:%S')}</span>"
        f"<b>{e(x['agent'])}</b>{' · claim ' + str(x['case']) if x.get('case') else ''}"
        f"<span class='m'>{e(str(x['message']))[:170]}</span></div>" for x in reversed(log[-14:]))
    return (f"<div class='board'><div class='board-title'>Agent pipeline</div>{flow}"
            f"<div class='log'><div class='board-title small'>Live activity</div>"
            f"{rows or '<div class=muted>Press Run to start the agents.</div>'}</div></div>")


def tier_pill(t: str) -> str:
    return f"<span class='tier {t}'>{t}</span>"


def risk_chart(res):
    """Seaborn bar chart of the Risk Model Agent's scores, highest first (Project A style)."""
    scores = sorted(res.risk.scores, key=lambda x: -x.probability)[:25]
    df = pd.DataFrame({"claim": [str(x.claim_number) for x in scores],
                       "probability": [x.probability for x in scores],
                       "tier": [x.tier for x in scores]})
    fig, ax = plt.subplots(figsize=(10, max(3.5, 0.3 * len(df) + 1.2)))
    sns.barplot(data=df, x="probability", y="claim", hue="tier", dodge=False, palette=TIER_COLORS,
                hue_order=[t for t in ("HIGH", "MEDIUM", "LOW") if t in set(df["tier"])], ax=ax)
    ax.axvline(res.risk.high_threshold, color="black", ls="--", lw=1, label=f"HIGH cutoff ({res.risk.high_threshold:.1%})")
    ax.axvline(res.risk.medium_threshold, color="black", ls=":", lw=1.2,
               label=f"MEDIUM cutoff ({res.risk.medium_threshold:.1%})")
    ax.axvline(REF["overall_fraud_rate"], color="#4C6A92", ls="-.", lw=1.2,
               label=f"Average claim ({REF['overall_fraud_rate']:.1%})")
    ax.xaxis.set_major_formatter(mtick.PercentFormatter(1.0))
    ax.set_title(f"Fraud probability by claim (top {len(df)} of {len(res.risk.scores)}, Risk Model Agent)")
    ax.set_xlabel("Fraud probability")
    ax.set_ylabel("")
    ax.legend(loc="lower right", fontsize=9)
    plt.tight_layout()
    plt.close(fig)
    return fig


def briefing_html(res) -> str:
    b = res.briefing
    n = {t: sum(s.tier == t for s in res.risk.scores) for t in ("HIGH", "MEDIUM", "LOW")}
    billed = {c.claim_number: c.billed_amount for c in res.intake.claims}
    held = sum(billed[c.claim.claim_number] for c in res.cases
               if c.memo and c.memo.recommended_action == "HOLD_AND_INVESTIGATE")
    kpis = (f"<div class='kpis'><div class='kpi'><b>{len(res.intake.claims)}</b><span>claims accepted</span></div>"
            f"<div class='kpi high'><b>{n['HIGH']}</b><span>high risk</span></div>"
            f"<div class='kpi medium'><b>{n['MEDIUM']}</b><span>medium risk</span></div>"
            f"<div class='kpi'><b>{len(res.cases)}</b><span>investigated in depth</span></div>"
            f"<div class='kpi'><b>${held:,.0f}</b><span>recommended to hold</span></div></div>")
    if not b:
        return kpis + "<div class='panel warn'>The Briefing Writer did not finish; the case files below are still complete.</div>"
    li = lambda xs: "".join(f"<li>{e(x)}</li>" for x in xs)  # noqa: E731
    ins = res.patterns.insights
    pats = "".join(f"<div class='pattern'><b>{e(p.title)}</b><p>{e(p.evidence)}</p>"
                   f"<span class='muted'>Claims: {', '.join(map(str, p.claim_numbers[:8]))}</span></div>"
                   for p in ins.patterns)
    return (kpis + f"<div class='panel'><h2>{e(b.headline)}</h2><p class='lead'>{e(b.summary)}</p>"
            f"<div class='two'><div><h3>Priority actions</h3><ul>{li(b.priority_actions)}</ul></div>"
            f"<div><h3>Patterns to watch</h3><ul>{li(b.patterns_to_watch)}</ul>"
            f"<h3>Staffing</h3><p>{e(b.staffing_note)}</p></div></div></div>"
            f"<div class='panel'><h3>🔎 Pattern Analyst: {e(ins.headline)}</h3>{pats}</div>")


def queue_html(res) -> str:
    flags = {f.claim_number: f for f in res.patterns.claim_flags}
    claims = {c.claim_number: c for c in res.intake.claims}
    investigated = {c.claim.claim_number for c in res.cases}
    rows = []
    for s in sorted(res.risk.scores, key=lambda s: -s.probability):
        c, f = claims[s.claim_number], flags[s.claim_number]
        red = [x for x in f.flags if not x.mitigating and x.rule_id != "AT_CEILING"]
        why = "; ".join(d.detail for d in s.drivers_up[:2]) or "No factor raises the risk"
        rows.append(f"<tr><td>{s.claim_number}{' 🕵️' if s.claim_number in investigated else ''}</td>"
                    f"<td>{tier_pill(s.tier)}</td><td class='num'>{s.probability:.1%}</td>"
                    f"<td>{e(pretty(c.specialty))}</td><td class='num'>{c.member_age:.0f}</td>"
                    f"<td class='num'>${c.billed_amount:,.2f}</td><td class='num'>{f.billed_to_allowed:.2f}×</td>"
                    f"<td class='num'>{len(red)}</td><td class='why'>{e(why)}</td></tr>")
    return ("<div class='panel'><p class='muted'>Every claim, highest risk first. 🕵️ = sent to the Case "
            "Investigator. Billed ÷ allowed at or under 1.02× is where historical fraud concentrates.</p>"
            "<div class='tablewrap'><table class='q'><thead><tr><th>Claim</th><th>Tier</th><th>Fraud prob.</th>"
            "<th>Specialty</th><th>Age</th><th>Billed</th><th>Billed ÷ allowed</th><th>Red flags</th>"
            f"<th>Top model reasons</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div></div>")


def cases_html(res) -> str:
    if not res.cases:
        return "<div class='panel'>No claims in this batch reached MEDIUM or HIGH risk, so nothing needed a full investigation.</div>"
    out = []
    for cf in res.cases:
        c, r, m, v = cf.claim, cf.risk, cf.memo, cf.review
        flags = "".join(f"<span class='flag {'good' if x.mitigating else ''}'>{e(x.description)} "
                        f"<i>{x.historical_fraud_rate:.0%} hist. fraud</i></span>" for x in cf.flags.flags)
        drivers = "".join(f"<li>▲ {e(d.detail)} <span class='muted'>(+{d.impact_pts:.1f} pts)</span></li>"
                          for d in r.drivers_up)
        drivers += "".join(f"<li>▼ {e(d.detail)} <span class='muted'>({d.impact_pts:.1f} pts)</span></li>"
                           for d in r.drivers_down)
        if m is None:
            body = "<div class='warn'>The investigator could not finish this case; review it manually.</div>"
        else:
            li = lambda xs: "".join(f"<li>{e(x)}</li>" for x in xs)  # noqa: E731
            qa = ("<span class='qa ok'>✅ QA approved" + (f" after {cf.revisions} revision" if cf.revisions else "")
                  + "</span>") if v and v.approved else "<span class='qa bad'>⚠️ QA not satisfied, check carefully</span>"
            body = (f"<div class='memo-head'><span class='action {m.recommended_action}'>"
                    f"{ACTION_LABEL[m.recommended_action]}</span>{qa}<span class='muted'>confidence: {m.confidence}</span></div>"
                    f"<p class='lead'>{e(m.headline)}</p><div class='two'><div><h4>Evidence</h4><ul>{li(m.evidence)}</ul>"
                    f"<h4>Likely scheme</h4><p>{e(m.fraud_scheme_hypothesis)}</p></div><div><h4>Records to request</h4>"
                    f"<ul>{li(m.records_to_request)}</ul><h4>Questions for the provider</h4><ul>{li(m.questions_for_provider)}</ul></div></div>")
            if v and v.issues:
                body += f"<details><summary>QA review notes</summary><ul>{li(v.issues)}</ul></details>"
        out.append(f"<div class='case'><div class='case-top'><div><div class='case-id'>Claim {c.claim_number}</div>"
                   f"<div class='muted'>{e(pretty(c.specialty))} · patient {c.member_age:.0f} · {c.process_date} · "
                   f"billed ${c.billed_amount:,.2f} vs allowed ${c.allowed_amount:,.2f}</div></div>"
                   f"<div class='prob'>{tier_pill(r.tier)}<b>{r.probability:.1%}</b></div></div>"
                   f"<div class='flags'>{flags}</div><details><summary>Why the model scored it this way</summary>"
                   f"<ul>{drivers}</ul></details>{body}</div>")
    return "".join(out)


def issues_html(res) -> str:
    if not res.intake.issues:
        return "<div class='panel'>✅ The Intake Agent found no data problems in this batch.</div>"
    rows = "".join(f"<tr><td>{i.row}</td><td>{i.claim_number or ''}</td><td>{e(i.problem)}</td>"
                   f"<td><span class='tag {i.action}'>{i.action}</span></td></tr>" for i in res.intake.issues)
    return ("<div class='panel'><table class='q'><thead><tr><th>Row</th><th>Claim</th><th>Problem</th><th>Action</th>"
            f"</tr></thead><tbody>{rows}</tbody></table></div>")


def answer_html(res, source) -> str:
    if source != "Incoming claims queue":
        return "<div class='panel muted'>Outcome check is only available for claims from the incoming queue.</div>"
    s = pd.DataFrame([{"claim": x.claim_number, "tier": x.tier} for x in res.risk.scores])
    s["fraud"] = s["claim"].map(ANSWERS)
    g = s.groupby("tier")["fraud"].agg(["size", "sum"]).reindex(["HIGH", "MEDIUM", "LOW"]).fillna(0).astype(int)
    rows = "".join(f"<tr><td>{tier_pill(t)}</td><td class='num'>{r['size']}</td><td class='num'>{r['sum']}</td>"
                   f"<td class='num'>{(r['sum'] / r['size'] if r['size'] else 0):.0%}</td></tr>" for t, r in g.iterrows())
    caught = s.loc[s.tier != "LOW", "fraud"].sum()
    return ("<div class='panel'><p>These claims were processed after the model's training cutoff, so the agents never "
            "saw their outcomes. Here is how the tiers lined up with what actually happened:</p>"
            "<table class='q small'><thead><tr><th>Tier</th><th>Claims</th><th>Actually fraud</th><th>Hit rate</th></tr>"
            f"</thead><tbody>{rows}</tbody></table><p><b>{caught} of {int(s['fraud'].sum())}</b> fraudulent claims in this "
            f"batch were flagged MEDIUM or HIGH. Average fraud rate overall is {REF['overall_fraud_rate']:.1%}.</p></div>")


# =============================================================================== callbacks
def run_desk(source, batch_size, specialty, max_cases, upload, seed):
    state, log = {}, []
    empty = ("",) * 5
    try:
        if source == "Upload a file":
            if upload is None:
                raise orchestrator.PipelineError("Upload a CSV or Excel file of claims first (or switch to the queue).")
            path = upload if isinstance(upload, str) else upload.name
            raw = pd.read_excel(path) if path.endswith((".xlsx", ".xls")) else pd.read_csv(path)
        else:
            pool = QUEUE if specialty == "All specialties" else QUEUE[QUEUE["specialty"] == specialty]
            raw = pool.sample(min(int(batch_size), len(pool)), random_state=int(seed))
        yield (board(state, log), *empty, None, gr.update(choices=[], value=None), "", None, None)

        for kind, payload in orchestrator.stream_pipeline(raw, int(max_cases)):
            if kind == "event":
                log.append(payload)
                if not payload.get("case"):
                    state[payload["agent"]] = payload
                yield (board(state, log), *empty, None, gr.update(), "", None, gr.update())
            else:
                res = payload
        usage = (f"<div class='muted foot'>Model: {MODEL} · {USAGE['calls']} Claude calls so far this session · "
                 f"{USAGE['input_tokens']:,} in / {USAGE['output_tokens']:,} out tokens</div>")
        choices = [f"{c.claim.claim_number} · {c.risk.tier} · "
                   f"{ACTION_LABEL[c.memo.recommended_action] if c.memo else 'no memo'}" for c in res.cases]
        yield (board(state, log), briefing_html(res) + usage, queue_html(res), cases_html(res), issues_html(res),
               answer_html(res, source), res.model_dump(), gr.update(choices=choices, value=choices[0] if choices else None),
               decisions_html({}), {"result": res.model_dump(), "decisions": {}}, risk_chart(res))
    except orchestrator.PipelineError as err:
        yield (board(state, log), f"<div class='panel warn'><b>The run stopped:</b> {e(str(err))}</div>",
               "", "", "", "", None, gr.update(), "", None, None)


def decisions_html(decisions: dict) -> str:
    if not decisions:
        return "<div class='muted'>No decisions recorded yet.</div>"
    rows = "".join(f"<tr><td>{k}</td><td>{e(v['ai'])}</td><td><b>{e(v['decision'])}</b></td><td>{e(v['note'])}</td></tr>"
                   for k, v in decisions.items())
    return ("<table class='q'><thead><tr><th>Claim</th><th>AI recommended</th><th>Your decision</th><th>Note</th>"
            f"</tr></thead><tbody>{rows}</tbody></table>")


def record_decision(store, case_label, decision, note):
    if not store or not case_label:
        return decisions_html({}), store, None
    claim = int(case_label.split(" · ")[0])
    case = next(c for c in store["result"]["cases"] if c["claim"]["claim_number"] == claim)
    ai = ACTION_LABEL[case["memo"]["recommended_action"]] if case.get("memo") else "No memo"
    store["decisions"][str(claim)] = {"ai": ai, "decision": decision, "note": note or "",
                                      "time": datetime.now().strftime("%Y-%m-%d %H:%M")}
    return decisions_html(store["decisions"]), store, export_report(store)


def export_report(store) -> str | None:
    if not store:
        return None
    r = store["result"]
    b = r.get("briefing") or {}
    lines = [f"# Fraud Investigation Desk report ({datetime.now():%Y-%m-%d %H:%M})", ""]
    if b:
        lines += [f"## {b['headline']}", "", b["summary"], "", "### Priority actions"] + \
                 [f"- {x}" for x in b["priority_actions"]] + ["", "### Patterns to watch"] + \
                 [f"- {x}" for x in b["patterns_to_watch"]] + ["", f"_Staffing:_ {b['staffing_note']}", ""]
    lines += ["## Case files", ""]
    for c in r["cases"]:
        m, d = c.get("memo"), store["decisions"].get(str(c["claim"]["claim_number"]))
        lines += [f"### Claim {c['claim']['claim_number']} ({c['risk']['tier']}, {c['risk']['probability']:.1%})"]
        if m:
            lines += [m["headline"], "", f"**AI recommendation:** {ACTION_LABEL[m['recommended_action']]}",
                      f"**Human decision:** {d['decision'] + ' (' + d['note'] + ')' if d else 'pending'}", "",
                      "Evidence:"] + [f"- {x}" for x in m["evidence"]] + \
                     ["", "Records to request:"] + [f"- {x}" for x in m["records_to_request"]] + [""]
    path = Path(tempfile.gettempdir()) / f"fraud_desk_report_{int(time.time())}.md"
    path.write_text("\n".join(lines))
    return str(path)


# =============================================================================== layout
CSS = """
:root{--ink:#14213d;--muted:#64748b;--line:#e2e8f0;--bg:#f8fafc;--hi:#c0392b;--med:#b9770e;--lo:#1e8449;--blue:#2563eb}
.gradio-container{max-width:1320px!important;margin:auto}
.hero{display:flex;gap:28px;justify-content:space-between;align-items:center;padding:28px 32px;border-radius:18px;
 background:linear-gradient(120deg,#0f172a 0%,#1e3a8a 60%,#2563eb 100%);color:#fff;margin-bottom:6px}
.hero h1{font-size:34px;margin:4px 0 8px;color:#fff!important}.hero p{max-width:640px;color:#dbeafe!important;margin:0;font-size:15px;line-height:1.5}
.eyebrow{font-size:12px;letter-spacing:.12em;text-transform:uppercase;color:#93c5fd!important}
.hero-stats{display:flex;gap:14px}.hero-stats div{background:rgba(255,255,255,.1);border:1px solid rgba(255,255,255,.18);
 border-radius:14px;padding:12px 16px;min-width:110px}.hero-stats b{font-size:24px;display:block;color:#fff!important}.hero-stats span{font-size:12px;color:#cbd5e1!important}
.board{background:#fff;border:1px solid var(--line);border-radius:16px;padding:18px}
.board-title{font-weight:700;color:var(--ink);margin-bottom:12px;font-size:15px}.board-title.small{font-size:13px;margin:14px 0 6px}
.flow{display:flex;align-items:center;gap:8px;overflow-x:auto;padding-bottom:6px}
.arrow{color:#94a3b8;font-size:22px}.parallel{display:flex;flex-direction:column;gap:8px;border:1px dashed #cbd5e1;border-radius:14px;padding:8px}
.par-label{font-size:10px;text-transform:uppercase;letter-spacing:.08em;color:var(--muted);text-align:center}
.agent{min-width:140px;max-width:170px;flex:1;border:1px solid var(--line);border-radius:12px;padding:10px;background:var(--bg);position:relative;transition:all .3s}
.agent-top{display:flex;gap:8px;align-items:flex-start}.icon{font-size:20px}.agent-name{font-weight:700;font-size:13px;color:var(--ink)}
.agent-kind{font-size:11px;color:var(--muted)}.agent-msg{font-size:12px;color:#334155;margin-top:6px;line-height:1.35;min-height:32px}
.secs{position:absolute;bottom:6px;right:10px;font-size:10px;color:var(--muted)}
.pill{display:inline-block;margin-top:6px;font-size:10px;text-transform:uppercase;padding:2px 7px;border-radius:10px;background:#e2e8f0;color:#475569;white-space:nowrap}
.agent.running{border-color:var(--blue);background:#eff6ff;box-shadow:0 0 0 3px rgba(37,99,235,.12);animation:pulse 1.4s infinite}
.pill.running{background:var(--blue);color:#fff}
.agent.done,.agent.complete{border-color:#86efac;background:#f0fdf4}.pill.done,.pill.complete{background:var(--lo);color:#fff}
.agent.error{border-color:#fca5a5;background:#fef2f2}.pill.error{background:var(--hi);color:#fff}
.agent.sent_back{border-color:#fcd34d;background:#fffbeb}.pill.sent_back{background:var(--med);color:#fff}
.human-gate{margin-top:10px;padding:8px 12px;border:1px dashed #94a3b8;border-radius:10px;font-size:13px;color:#334155;background:#fff}
@keyframes pulse{50%{box-shadow:0 0 0 6px rgba(37,99,235,.05)}}
.log{max-height:260px;overflow:auto}.log-row{font-size:12px;padding:5px 8px;border-left:3px solid #cbd5e1;margin:3px 0;background:var(--bg);border-radius:4px}
.log-row.done,.log-row.complete{border-color:var(--lo)}.log-row.sent_back{border-color:var(--med)}.log-row.error{border-color:var(--hi)}.log-row.running{border-color:var(--blue)}
.log-row .t{color:var(--muted);margin-right:8px;font-family:monospace}.log-row .m{margin-left:8px;color:#334155}
.muted{color:var(--muted);font-size:13px}.foot{margin-top:10px}
.kpis{display:flex;gap:12px;margin-bottom:12px;flex-wrap:wrap}.kpi{flex:1;min-width:130px;background:#fff;border:1px solid var(--line);border-radius:14px;padding:14px}
.kpi b{font-size:26px;color:var(--ink);display:block}.kpi span{font-size:12px;color:var(--muted)}.kpi.high b{color:var(--hi)}.kpi.medium b{color:var(--med)}
.panel{background:#fff;border:1px solid var(--line);border-radius:16px;padding:20px 22px;margin-bottom:12px}.panel.warn,.warn{background:#fffbeb;border-color:#fcd34d}
.panel h2{margin:0 0 8px;color:var(--ink);font-size:21px}.panel h3{color:var(--ink);font-size:15px;margin:12px 0 6px}
.lead{font-size:15px;line-height:1.55;color:#1e293b}.two{display:grid;grid-template-columns:1fr 1fr;gap:22px}
.pattern{border-left:3px solid var(--blue);padding:6px 12px;margin:8px 0;background:var(--bg);border-radius:6px}.pattern p{margin:4px 0}
.tablewrap{max-height:520px;overflow:auto}table.q{width:100%;border-collapse:collapse;font-size:13px}
table.q th{position:sticky;top:0;background:#f1f5f9;text-align:left;padding:8px;color:#334155;font-weight:600}
table.q th,table.q td{border:none!important;border-bottom:1px solid #eef2f7!important}table.q td{padding:7px 8px}table.q td.num{text-align:right;font-variant-numeric:tabular-nums}
table.q td.why{color:#475569;font-size:12px}table.small{max-width:480px}
.tier{font-size:11px;font-weight:700;padding:2px 8px;border-radius:10px;color:#fff}.tier.HIGH{background:var(--hi)}.tier.MEDIUM{background:var(--med)}.tier.LOW{background:var(--lo)}
.case{background:#fff;border:1px solid var(--line);border-radius:16px;padding:18px 22px;margin-bottom:14px}
.case-top{display:flex;justify-content:space-between;align-items:center}.case-id{font-size:18px;font-weight:700;color:var(--ink)}
.prob{text-align:right}.prob b{display:block;font-size:26px;color:var(--ink)}
.flags{margin:10px 0;display:flex;flex-wrap:wrap;gap:6px}.flag{font-size:11.5px;background:#fef2f2;border:1px solid #fecaca;color:#7f1d1d;border-radius:8px;padding:3px 8px}
.flag.good{background:#f0fdf4;border-color:#bbf7d0;color:#14532d}.flag i{opacity:.7;font-style:normal;margin-left:4px}
.memo-head{display:flex;gap:10px;align-items:center;margin:12px 0 6px}.action{font-weight:700;font-size:13px;padding:5px 12px;border-radius:8px;color:#fff}
.action.HOLD_AND_INVESTIGATE{background:var(--hi)}.action.REQUEST_RECORDS{background:var(--med)}.action.PAY_AND_MONITOR{background:var(--lo)}
.qa{font-size:12px;padding:3px 9px;border-radius:8px}.qa.ok{background:#f0fdf4;color:#14532d}.qa.bad{background:#fffbeb;color:#78350f}
.case h4{margin:10px 0 4px;font-size:13px;color:var(--ink)}.case ul{margin:0;padding-left:18px;font-size:13px}.case li{margin:2px 0}
details{margin-top:8px;font-size:13px}summary{cursor:pointer;color:var(--blue)}
.tag{font-size:11px;padding:2px 8px;border-radius:8px}.tag.rejected{background:#fef2f2;color:#991b1b}.tag.fixed{background:#eff6ff;color:#1e40af}
#run-btn{font-size:16px;font-weight:700;padding:14px;background:linear-gradient(90deg,#1e3a8a,#2563eb)!important;color:#fff!important;border:none}
"""


def build() -> gr.Blocks:
    with gr.Blocks(title="Fraud Investigation Desk") as demo:
        gr.HTML(hero())
        store = gr.State(None)
        with gr.Row(equal_height=False):
            with gr.Column(scale=1, min_width=300):
                gr.Markdown("### 1 · Choose the claims")
                source = gr.Radio(["Incoming claims queue", "Upload a file"], value="Incoming claims queue",
                                  label="Where do the claims come from?")
                with gr.Group(visible=True) as queue_box:
                    batch = gr.Slider(10, 150, value=40, step=5, label="How many claims to triage")
                    spec = gr.Dropdown(SPECIALTY_CHOICES, value="All specialties", label="Specialty focus")
                    seed = gr.Number(value=7, precision=0, label="Batch number (pick another for a new batch)")
                with gr.Group(visible=False) as upload_box:
                    upload = gr.File(label="Claims file (CSV or Excel)", file_types=[".csv", ".xlsx", ".xls"])
                    gr.File(value=str(ROOT / "data" / "sample_upload.csv"), label="Template: sample_upload.csv",
                            interactive=False)
                gr.Markdown("### 2 · How deep to dig")
                max_cases = gr.Slider(1, 12, value=6, step=1, label="Claims to investigate in depth",
                                      info="Highest-risk first. Each one gets a memo and a QA review.")
                run = gr.Button("▶  Run the agents", variant="primary", elem_id="run-btn")
                gr.Examples(EXAMPLES, inputs=[source, batch, spec, max_cases, seed],
                            label="Example batches: click one, then Run")
                gr.Markdown("<span class='muted'>A run takes about 1-2 minutes. Watch each agent hand off to the "
                            "next on the right.</span>")
            with gr.Column(scale=3):
                board_html = gr.HTML(board({}, []))
        with gr.Tabs():
            with gr.Tab("📋 Briefing"):
                briefing = gr.HTML("<div class='panel muted'>The manager briefing appears here after a run.</div>")
            with gr.Tab("📊 Risk queue"):
                chart = gr.Plot(label="Risk Model Agent scores")
                queue = gr.HTML()
            with gr.Tab("🕵️ Case files"):
                cases = gr.HTML()
            with gr.Tab("🧑‍⚖️ Decide"):
                gr.Markdown("**Human in the loop.** The agents recommend; you decide. Record a decision for each "
                            "case, then download the signed-off report.")
                with gr.Row():
                    case_pick = gr.Dropdown([], label="Case")
                    decision = gr.Radio(["Approve AI recommendation", "Hold & investigate", "Request records",
                                         "Pay & monitor"], value="Approve AI recommendation", label="Your decision")
                note = gr.Textbox(label="Note (optional)", placeholder="e.g. provider already under review")
                record = gr.Button("Record decision", variant="primary")
                decisions = gr.HTML()
                report = gr.File(label="Download report (Markdown)")
            with gr.Tab("🧾 Data issues"):
                issues = gr.HTML()
            with gr.Tab("🎯 Outcome check"):
                answer = gr.HTML("<div class='panel muted'>After a run, see how the risk tiers compare with what "
                                 "actually happened to these claims.</div>")
            with gr.Tab("🔗 Handoffs (JSON)"):
                gr.Markdown("The validated data each agent passed to the next (the contracts in `contracts.py`).")
                trace = gr.JSON()

        source.change(lambda s: (gr.update(visible=s != "Upload a file"), gr.update(visible=s == "Upload a file")),
                      source, [queue_box, upload_box])
        run.click(run_desk, [source, batch, spec, max_cases, upload, seed],
                  [board_html, briefing, queue, cases, issues, answer, trace, case_pick, decisions, store, chart])
        record.click(record_decision, [store, case_pick, decision, note], [decisions, store, report])
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--share", action="store_true", help="create a public gradio.live link")
    args = ap.parse_args()
    build().launch(share=args.share, theme=gr.themes.Soft(primary_hue="blue", font=gr.themes.GoogleFont("Inter")),
                   css=CSS)
