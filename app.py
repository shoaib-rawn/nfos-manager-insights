"""
NFOS Manager Insights: Streamlit app for the shop owner.
Dashboard and saved reports are open to everyone (pure Python, instant, no AI cost).
Live AI runs need the owner's password.
"""
# CrewAI needs a newer SQLite than Streamlit Cloud has: use pysqlite3 when it is installed
try:
    __import__("pysqlite3")
    import sys
    sys.modules["sqlite3"] = sys.modules.pop("pysqlite3")
except ImportError:
    pass

import hmac
import json
import os
from pathlib import Path

import pandas as pd
import streamlit as st

import analytics as A

st.set_page_config(page_title="NFOS Manager Insights", page_icon="📊", layout="wide")
HERE = Path(__file__).parent
MAX_RUNS = 3          # live runs per browser session
MAX_CHARS = 300       # longest question allowed

def secret(name, default=""):
    try:
        return st.secrets[name]
    except Exception:
        return os.environ.get(name, default)

@st.cache_resource(show_spinner="Loading the AI team...")
def load_team():
    """Import CrewAI only when a live run is requested, so the first page loads fast."""
    os.environ["GROQ_API_KEY"] = secret("GROQ_API_KEY")
    if secret("NFOS_MODEL"):
        os.environ["NFOS_MODEL"] = secret("NFOS_MODEL")
    import team
    return team

def rs(x):
    return f"Rs {x:,}"

def trace_table(trace):
    return pd.DataFrame([{"Specialist": A.TOOL_OWNER.get(c["tool"], "?"), "Tool": c["tool"],
                          "Arguments": json.dumps(c["arguments"], ensure_ascii=False)} for c in trace])

def show_verification(v, seconds=None, tokens=None):
    c = st.columns(4)
    c[0].metric("Key facts correct", f"{v['facts_found']}/{v['facts_total']}")
    c[1].metric("Invented numbers", len(v["invented_numbers"]))
    c[2].metric("Findings without evidence", len(v["findings_without_evidence"]))
    c[3].metric("Specialists used", f"{len(v['specialists_used'])} of 4")
    notes = [f"Tool calls: {v['tool_calls']}", f"Specialists: {', '.join(v['specialists_used']) or 'none'}"]
    if seconds is not None:
        notes.append(f"Time: {seconds} s")
    if tokens:
        notes.append(f"Tokens: {tokens:,}")
    notes.append("₹ sign used: " + ("yes" if v["uses_rupee_sign"] else "no"))
    notes.append("Policy decision named: " + ("yes" if v["policy_decision_named"] else "no"))
    st.caption(" | ".join(notes))
    if v["missing_facts"]:
        st.warning("Missing key facts: " + "; ".join(v["missing_facts"]))
    if v["invented_numbers"]:
        st.error("Numbers no tool produced: " + ", ".join(v["invented_numbers"]))
    for f in v["findings_without_evidence"]:
        st.error("Finding without evidence: " + f)

def load_saved(filename):
    path = HERE / filename
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    report = A.get_report(data["raw"])
    markdown = A.report_to_markdown(report, data["raw"])
    return {"markdown": markdown, "trace": data["trace"], "seconds": round(data["seconds"]),
            "verification": A.verify(markdown, report, data["trace"])}

# ==========================================
# HEADER
# ==========================================
st.title("NFOS Manager Insights")
st.caption("A supervisor and four specialist AI agents analyse the orders of Nature's Fresh Organic Store, "
           "Islamabad. Order history is synthetic (Sep to Nov 2026); products and prices come from the real "
           "NFOS rate list.")
tab_dash, tab_saved, tab_live = st.tabs(["📊 Dashboard", "🗂️ AI reports (saved)", "🤖 Ask the team (live)"])

# ==========================================
# TAB 1: DASHBOARD (Python only)
# ==========================================
with tab_dash:
    kpi = A.kpi_summary()
    st.caption(f"Period: {kpi['period']}. Every number on this tab is calculated by Python, with no AI.")
    c = st.columns(4)
    c[0].metric("Delivered sales", rs(kpi["delivered_sales_rs"]))
    c[1].metric("Delivered orders", f"{kpi['delivered_orders']} of {kpi['total_orders']}")
    c[2].metric("Average order value", rs(kpi["avg_order_value_rs"]))
    c[3].metric("Cancellation rate", f"{kpi['cancellation_rate_pct']}%",
                help=f"Policy decision: {A.policy_decision(kpi['cancellation_rate_pct'])}")

    left, right = st.columns(2)
    with left:
        st.subheader("Sales by month (Rs)")
        st.bar_chart(pd.DataFrame(A.sales_by("month")).set_index("month")["sales_rs"])
    with right:
        st.subheader("Sales by category (Rs)")
        st.bar_chart(pd.DataFrame(A.sales_by("category", top=20)).set_index("category")["sales_rs"],
                     horizontal=True)

    st.subheader("Where orders fail (per order)")
    fails = pd.DataFrame(A.order_failures("zone+payment"))
    fails["policy decision"] = fails["cancel_rate_pct"].apply(A.policy_decision)
    for _, r in fails[fails["cancel_rate_pct"] > 10].iterrows():
        st.error(f"{r['zone']} + {r['payment']}: {r['cancel_rate_pct']}% cancelled "
                 f"({r['cancelled']} of {r['orders']} orders) → {r['policy decision']}")
    st.dataframe(fails, hide_index=True)

    st.subheader("Money in failed orders")
    lost = A.revenue_at_risk()
    c = st.columns(3)
    c[0].metric("Cancelled + returned", rs(lost["lost_rs"]))
    c[1].metric("Cancelled", rs(lost["cancelled_rs"]))
    c[2].metric("Returned", rs(lost["returned_rs"]))
    st.dataframe(pd.DataFrame(A.revenue_at_risk("zone+payment")), hide_index=True)

    st.subheader("Pack sizes customers buy")
    st.dataframe(pd.DataFrame(A.size_demand()), hide_index=True)

# ==========================================
# TAB 2: SAVED AI REPORTS (no AI cost)
# ==========================================
with tab_saved:
    SAVED = {name: run for name, run in {
        "Hierarchical (supervisor decides)": load_saved("hier_run.json"),
        "Sequential (fixed order)": load_saved("seq_run.json")}.items() if run}
    if not SAVED:
        st.info("No saved runs found (seq_run.json, hier_run.json).")
    else:
        choice = st.radio("Run", list(SAVED), horizontal=True)
        run = SAVED[choice]
        show_verification(run["verification"], run["seconds"])
        st.markdown(run["markdown"])
        with st.expander("Every tool call in this run"):
            st.dataframe(trace_table(run["trace"]), hide_index=True)

        st.subheader("Both runs compared")
        st.dataframe(pd.DataFrame([{
            "Run": name, "Seconds": r["seconds"], "Tool calls": r["verification"]["tool_calls"],
            "Specialists": ", ".join(r["verification"]["specialists_used"]),
            "Key facts": f"{r['verification']['facts_found']}/{r['verification']['facts_total']}",
            "Invented numbers": len(r["verification"]["invented_numbers"]),
            "Findings without evidence": len(r["verification"]["findings_without_evidence"]),
        } for name, r in SAVED.items()]), hide_index=True)

        pdf = HERE / "NFOS_Management_Report.pdf"
        if pdf.exists():
            st.download_button("Download the PDF report", pdf.read_bytes(), file_name=pdf.name,
                               mime="application/pdf")

# ==========================================
# TAB 3: LIVE TEAM (owner's password)
# ==========================================
with tab_live:
    st.write("Run the AI team yourself. On Groq's free tier a run takes 3 to 10 minutes, "
             "most of it waiting for rate limits.")
    expected = secret("APP_PASSWORD")
    if not expected:
        st.info("Live runs are switched off (no APP_PASSWORD is set).")
    else:
        password = st.text_input("Owner password", type="password")
        if not hmac.compare_digest(password, expected):
            if password:
                st.error("Wrong password.")
            st.caption("The Dashboard and saved reports are open to everyone; live runs need the owner's password.")
        else:
            st.session_state.setdefault("runs", 0)
            options = ["Full management report (supervisor decides)",
                       "My own question (supervisor decides)",
                       "Fixed monthly report (sequential)"]
            mode = st.radio("What should the team do?", options)
            question = ""
            if mode == options[1]:
                question = st.text_area(f"Your question (max {MAX_CHARS} characters)",
                                        "Why are orders failing outside Islamabad, and how much money does it cost?",
                                        max_chars=MAX_CHARS)
            runs_left = MAX_RUNS - st.session_state["runs"]
            can_run = runs_left > 0 and (mode != options[1] or question.strip())
            st.caption(f"Runs left in this session: {runs_left}. "
                       "Please don't click anything while the team is working.")

            if st.button("Run the team", type="primary", disabled=not can_run):
                team = load_team()
                st.session_state["runs"] += 1
                try:
                    with st.spinner("The team is working: the supervisor is delegating to the specialists..."):
                        if mode == options[2]:
                            result = team.run_team("sequential")
                        elif mode == options[0]:
                            result = team.run_team("hierarchical", team.FULL_REPORT_QUESTION, min_specialists=3)
                        else:
                            result = team.run_team("hierarchical", question, min_specialists=1)
                    st.session_state["last_result"] = result
                except team.DailyLimitError as e:
                    st.error(str(e))
                except Exception as e:
                    st.error(f"The team could not finish: {type(e).__name__}: {str(e)[:300]}")

            result = st.session_state.get("last_result")
            if result:
                st.subheader("Result")
                if not result["evidence_ok"]:
                    st.warning("Too few specialists produced evidence: do not trust this report.")
                show_verification(result["verification"], result["seconds"], result["tokens"])
                st.markdown(result["markdown"])
                with st.expander("Every tool call in this run"):
                    st.dataframe(trace_table(result["trace"]), hide_index=True)
                st.download_button("Download this report (Markdown)", result["markdown"],
                                   file_name="nfos_team_report.md")
