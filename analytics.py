"""
NFOS Manager Insights: data, analytics, report model and verification.
Pure Python with no LLM calls, so everything in this file is free and instant.
"""
import json
import re
from pathlib import Path
from typing import List

import pandas as pd
from pydantic import BaseModel, Field

HERE = Path(__file__).parent
POLICY_PATH = HERE / "nfos_policy.txt"
MIN_LINES = 5            # products with fewer line items are left out of failure tables
MIN_JUDGE_LINES = 10     # policy: judge a product only with at least this many line items

# ==========================================
# DATA
# ==========================================
orders = pd.read_csv(HERE / "nfos_orders_synthetic.csv", parse_dates=["date"], keep_default_na=False)
orders["size"] = orders["size"].astype(str)
orders["month"] = orders["date"].dt.strftime("%Y-%m")
orders["item"] = (orders["name"] + " " + orders["size"]).str.strip()   # e.g. "Coconut Oil 250 ML"
VALID_CATEGORIES = sorted(orders["category"].unique())
OVERALL_WORDS = {"", "overall", "all", "total", "none", "all categories"}

def read_policy_text():
    return POLICY_PATH.read_text(encoding="utf-8")

def _pick_category(category=""):
    """'' or 'all' means all categories. Matching ignores case. An unknown name raises a clear error."""
    text = str(category or "").strip()
    if text.lower() in OVERALL_WORDS:
        return orders
    match = [c for c in VALID_CATEGORIES if c.casefold() == text.casefold()]
    if not match:
        raise ValueError(f"Unknown category '{category}'. Valid: {', '.join(VALID_CATEGORIES)}")
    return orders[orders["category"] == match[0]]

def _records(table):
    return json.loads(table.to_json(orient="records"))

# ==========================================
# ANALYTICS (Pandas does all the maths)
# ==========================================
def kpi_summary():
    o = orders.drop_duplicates("order_id")
    delivered = orders[orders["status"] == "Delivered"]
    n_delivered = delivered["order_id"].nunique()
    sales = int(delivered["amount"].sum())
    return {"period": f"{orders['date'].min():%d %b %Y} to {orders['date'].max():%d %b %Y}",
            "total_orders": int(len(o)),
            "delivered_orders": int(n_delivered),
            "delivered_sales_rs": sales,
            "avg_order_value_rs": round(sales / n_delivered) if n_delivered else 0,
            "cancellation_rate_pct": round(100 * (o["status"] == "Cancelled").mean(), 1),
            "return_rate_pct": round(100 * (o["status"] == "Returned").mean(), 1)}

SALES_DIMENSIONS = {"category": "category", "month": "month", "city": "city",
                    "zone": "zone", "payment": "payment", "product": "item"}

def sales_by(dimension, category="", top=10):
    if dimension not in SALES_DIMENSIONS:
        raise ValueError(f"Unknown dimension '{dimension}'. Valid: {', '.join(SALES_DIMENSIONS)}")
    top = max(1, min(int(top), 20))
    data = _pick_category(category)
    data = data[data["status"] == "Delivered"]
    if data.empty:
        return []
    col = SALES_DIMENSIONS[dimension]
    table = (data.groupby(col).agg(sales_rs=("amount", "sum"), qty=("qty", "sum"),
                                   orders=("order_id", "nunique"))
                 .sort_values("sales_rs", ascending=False).reset_index())
    table["share_pct"] = (100 * table["sales_rs"] / table["sales_rs"].sum()).round(1)
    table = table.sort_values(col) if dimension == "month" else table.head(top)
    return _records(table.rename(columns={col: dimension}))

FAIL_GROUPS = {"": [], "zone": ["zone"], "payment": ["payment"], "city": ["city"],
               "zone+payment": ["zone", "payment"]}

def order_failures(by="", category=""):
    """Cancellation and return rates per ORDER (the status belongs to the whole order)."""
    by = "" if str(by).strip().lower() in OVERALL_WORDS else str(by).strip()
    if by not in FAIL_GROUPS:
        raise ValueError(f"Unknown grouping '{by}'. Valid: 'overall', 'zone', 'payment', 'city', 'zone+payment'")
    o = _pick_category(category).drop_duplicates("order_id")
    if o.empty:
        return []
    o = o.assign(cancelled=(o["status"] == "Cancelled").astype(int),
                 returned=(o["status"] == "Returned").astype(int))
    keys = FAIL_GROUPS[by]
    if keys:
        table = o.groupby(keys).agg(orders=("order_id", "count"), cancelled=("cancelled", "sum"),
                                    returned=("returned", "sum")).reset_index()
    else:
        table = pd.DataFrame([{"orders": len(o), "cancelled": int(o["cancelled"].sum()),
                               "returned": int(o["returned"].sum())}])
    table["cancel_rate_pct"] = (100 * table["cancelled"] / table["orders"]).round(1)
    table["return_rate_pct"] = (100 * table["returned"] / table["orders"]).round(1)
    return _records(table.sort_values("cancel_rate_pct", ascending=False))

def product_failures(category="", top=10):
    top = max(1, min(int(top), 20))
    data = _pick_category(category)
    table = (data.assign(failed=data["status"].isin(["Cancelled", "Returned"]).astype(int))
                 .groupby("item").agg(lines=("order_id", "count"), failed_lines=("failed", "sum"))
                 .reset_index())
    table = table[table["lines"] >= MIN_LINES]
    if table.empty:
        return []
    table["fail_rate_pct"] = (100 * table["failed_lines"] / table["lines"]).round(1)
    table = table.sort_values(["fail_rate_pct", "lines"], ascending=False).head(top)
    return _records(table.rename(columns={"item": "product"}))

def size_demand(category=""):
    data = _pick_category(category)
    data = data[data["status"] == "Delivered"].copy()
    if data.empty:
        return []
    data["size"] = data["size"].replace("", "No size (fixed pack)")
    table = (data.groupby("size").agg(qty=("qty", "sum"), sales_rs=("amount", "sum"))
                 .sort_values("qty", ascending=False).reset_index())
    table["qty_share_pct"] = (100 * table["qty"] / table["qty"].sum()).round(1)
    return _records(table.head(10))

LOST_GROUPS = {"": [], "zone": ["zone"], "payment": ["payment"],
               "zone+payment": ["zone", "payment"], "category": ["category"]}

def revenue_at_risk(by=""):
    """Money (Rs) in cancelled and returned orders, overall or per group."""
    by = "" if str(by).strip().lower() in OVERALL_WORDS else str(by).strip()
    if by not in LOST_GROUPS:
        raise ValueError(f"Unknown grouping '{by}'. Valid: 'overall', 'zone', 'payment', 'zone+payment', 'category'")
    lost = orders[orders["status"].isin(["Cancelled", "Returned"])]
    total_lost = int(lost["amount"].sum())
    keys = LOST_GROUPS[by]
    if not keys:
        return {"lost_rs": total_lost,
                "cancelled_rs": int(lost.loc[lost["status"] == "Cancelled", "amount"].sum()),
                "returned_rs": int(lost.loc[lost["status"] == "Returned", "amount"].sum()),
                "lost_orders": int(lost["order_id"].nunique()),
                "lost_vs_delivered_pct": round(100 * total_lost / kpi_summary()["delivered_sales_rs"], 1)}
    table = (lost.groupby(keys).agg(lost_rs=("amount", "sum"), lost_orders=("order_id", "nunique"))
                 .sort_values("lost_rs", ascending=False).reset_index())
    table["share_of_lost_pct"] = (100 * table["lost_rs"] / total_lost).round(1) if total_lost else 0.0
    return _records(table)

def payment_mix(dimension="payment"):
    if dimension not in ("payment", "zone"):
        raise ValueError("dimension must be 'payment' or 'zone'")
    d = orders[orders["status"] == "Delivered"]
    table = (d.groupby(dimension).agg(sales_rs=("amount", "sum"), orders=("order_id", "nunique"))
               .sort_values("sales_rs", ascending=False).reset_index())
    table["avg_order_value_rs"] = (table["sales_rs"] / table["orders"]).round().astype(int)
    table["share_pct"] = (100 * table["sales_rs"] / table["sales_rs"].sum()).round(1)
    return _records(table)

def policy_decision(rate_pct):
    """The same thresholds as the policy file."""
    if rate_pct < 5:
        return "acceptable"
    if rate_pct <= 10:
        return "monitor"
    return "management intervention"

# ==========================================
# REPORT MODEL (Pydantic checks the agents' JSON in Python)
# ==========================================
class Finding(BaseModel):
    area: str = Field(description="Sales, Operations, Product or Finance")
    finding: str = Field(description="What was found, in one sentence")
    evidence: str = Field(description="The exact numbers from the specialists that support it")
    limitation: str = Field(description="What this finding cannot tell us")

class Recommendation(BaseModel):
    action: str = Field(description="What the owner could do")
    based_on: str = Field(description="The numbers this recommendation is based on")
    needs_owner_approval: bool = Field(description="True for price changes, discontinuing products "
                                                   "or stopping cash on delivery")

class ManagementReport(BaseModel):
    summary: str = Field(description="Three or four sentences for a busy owner")
    findings: List[Finding]
    recommendations: List[Recommendation]
    limitations: List[str]

def get_report(raw_text):
    """Find the JSON object in the agent's answer and validate it with Pydantic (None if it fails)."""
    raw = raw_text or ""
    start, end = raw.find("{"), raw.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        return ManagementReport.model_validate_json(raw[start:end + 1])
    except Exception:
        return None

def report_to_markdown(rep, raw_text=""):
    if rep is None:
        return "Structured report unavailable; raw answer:\n\n" + (raw_text or "")
    lines = ["#### Summary", rep.summary, "", "#### Findings"]
    lines += [f"- **{f.area}:** {f.finding}  \n  Evidence: {f.evidence}  \n  Limitation: {f.limitation}"
              for f in rep.findings]
    lines += ["", "#### Recommendations"]
    lines += [f"- {r.action}{' **(needs owner approval)**' if r.needs_owner_approval else ''}  \n"
              f"  Based on: {r.based_on}" for r in rep.recommendations]
    lines += ["", "#### Limitations"] + [f"- {x}" for x in rep.limitations]
    return "\n".join(lines)

# ==========================================
# VERIFICATION (Python checks every report; no LLM)
# ==========================================
TOOL_OWNER = {"KPI Summary": "Sales", "Sales Breakdown": "Sales",
              "Order Failures": "Operations", "Read Policy": "Operations",
              "Product Report": "Product", "Size Demand": "Product",
              "Revenue At Risk": "Finance", "Payment Mix": "Finance"}
NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")

def _norm(n):
    n = n.replace(",", "")
    return n.rstrip("0").rstrip(".") if "." in n else n

def numbers_in(text):
    return {_norm(n) for n in NUM.findall(text or "")}

def has_number(text, value):
    forms = {f"{value:,}", str(value)} if isinstance(value, int) else {str(value), f"{value:.1f}"}
    return any(re.search(rf"(?<![\d.]){re.escape(f)}(?!\d)", text) for f in forms)

def reference_facts():
    kpi = kpi_summary()
    top_cat = sales_by("category", top=1)[0]
    worst = order_failures("zone+payment")[0]
    worst_lost = next(r for r in revenue_at_risk("zone+payment")
                      if r["zone"] == worst["zone"] and r["payment"] == worst["payment"])
    best_month = max(sales_by("month"), key=lambda m: m["sales_rs"])
    facts = {
        "Delivered sales (Rs)": kpi["delivered_sales_rs"],
        "Overall cancellation %": kpi["cancellation_rate_pct"],
        f"Top category ({top_cat['category']}) share %": top_cat["share_pct"],
        f"Worst group ({worst['zone']} + {worst['payment']}) cancel %": worst["cancel_rate_pct"],
        "Money lost overall (Rs)": revenue_at_risk()["lost_rs"],
        "Money lost in worst group (Rs)": worst_lost["lost_rs"],
        f"Best month ({best_month['month']}) sales (Rs)": best_month["sales_rs"],
    }
    return facts, policy_decision(worst["cancel_rate_pct"])

FACTS, WORST_DECISION = reference_facts()

def verify(report_md, report, trace, question=""):
    """All checks from notebook Cells 10 and 10b, returned as a dictionary."""
    allowed = numbers_in(json.dumps([c["result"] for c in trace]) + read_policy_text()
                         + question + f" {MIN_JUDGE_LINES} ")
    invented = sorted((n for n in numbers_in(report_md) - allowed if float(n) > 10), key=float)
    worked = {TOOL_OWNER.get(c["tool"], "?") for c in trace} - {"?"}
    no_evidence = [] if report is None else [
        f"{f.area}: {f.finding}" for f in report.findings
        if not any(w.lower() in f.area.lower() for w in worked)]
    found = {label: has_number(report_md, value) for label, value in FACTS.items()}
    return {"facts_found": sum(found.values()), "facts_total": len(found),
            "missing_facts": [k for k, ok in found.items() if not ok],
            "invented_numbers": invented,
            "findings_without_evidence": no_evidence,
            "uses_rupee_sign": "₹" in report_md,
            "policy_decision_named": WORST_DECISION.split()[-1] in report_md.lower(),
            "specialists_used": sorted(worked),
            "tool_calls": len(trace)}

if __name__ == "__main__":          # quick self-test: python analytics.py
    print(kpi_summary())
    print(FACTS, WORST_DECISION)
