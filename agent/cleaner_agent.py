"""
cleaner_agent.py — LangGraph-powered Data Cleaning Agent

Graph Flow:
  [START]
     ↓
  [analyze]   → LLM reads dataset profile, identifies issues
     ↓
  [plan]      → LLM decides which cleaning tools to apply
     ↓
  [execute]   → Pandas tools run each cleaning step
     ↓
  [reflect]   → LLM checks if data is clean enough
     ↓
  [plan] ←── LOOP (max 2 iterations if issues remain)
     ↓
  [report]    → LLM writes a final cleaning summary
     ↓
  [END]

This covers:
  Unit I  — LLM as agent core, perception → reasoning → action
  Unit II — Goal-based agent, tool chaining, workflow orchestration
  Unit III— Reflection loop (self-improving), error handling, prompt engineering
"""

from io import StringIO
import json
import operator
import re
import pandas as pd
from typing import Annotated
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, END
import google.generativeai as genai
import os
from dotenv import load_dotenv


load_dotenv()

from agent.tools import (
    remove_duplicates,
    handle_missing_values,
    fix_data_types,
    clean_text_columns,
    remove_outliers,
    standardize_dates,
    get_dataframe_profile,
)

# ─────────────────────────────────────────────
# Agent State Schema
# ─────────────────────────────────────────────

class AgentState(TypedDict):
    df_json: str                                    # DataFrame serialized as JSON
    file_name: str                                  # Original filename
    analysis: str                                   # LLM's issue analysis
    plan: list[str]                                 # Ordered list of tool names to run
    cleaning_log: Annotated[list[str], operator.add]  # Appended log from each execute
    iterations: int                                 # How many reflect→plan loops done
    report: str                                     # Final cleaning report
    done: bool                                      # Reflect decision flag


# ─────────────────────────────────────────────
# LLM Setup
# ─────────────────────────────────────────────

genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))


model = genai.GenerativeModel("models/gemini-2.5-flash")


VALID_TOOLS = [
    "remove_duplicates",
    "handle_missing_values",
    "fix_data_types",
    "clean_text_columns",
    "remove_outliers",
    "standardize_dates",
]

TOOL_MAP = {
    "remove_duplicates": remove_duplicates,
    "handle_missing_values": handle_missing_values,
    "fix_data_types": fix_data_types,
    "clean_text_columns": clean_text_columns,
    "remove_outliers": remove_outliers,
    "standardize_dates": standardize_dates,
}


# ─────────────────────────────────────────────
# NODE 1: Analyze — Perceive the dataset
# ─────────────────────────────────────────────

def analyze_node(state: AgentState) -> dict:
    """
    PERCEIVE step: Read dataset, extract profile, ask LLM to identify issues.
    Covers: Unit I — Intelligent agents: perception and reasoning
    """
    df = pd.read_json(StringIO(state["df_json"]), orient="records")
    profile = get_dataframe_profile(df)

    prompt = f"""You are an expert data quality analyst. 
Carefully examine this dataset profile and identify ALL data quality issues present.

=== DATASET PROFILE ===
{profile}

List every issue you detect: missing values, duplicates, wrong data types, 
messy text, outliers, inconsistent date formats, etc.
Be specific about which columns are affected."""

    response = model.generate_content(prompt)
    return {"analysis": str(response.text)}


# ─────────────────────────────────────────────
# NODE 2: Plan — Decide which tools to run
# ─────────────────────────────────────────────

def plan_node(state: AgentState) -> dict:
    """
    DELIBERATE step: LLM selects the appropriate cleaning tools in order.
    Covers: Unit II — Planning and decision-making, goal-based agent
    """
    already_done = state["cleaning_log"]

    prompt = f"""You are a data cleaning agent deciding which cleaning operations to perform.

=== DATA QUALITY ISSUES DETECTED ===
{state['analysis']}

=== ALREADY COMPLETED (do not repeat unless needed) ===
{json.dumps(already_done, indent=2)}

=== AVAILABLE TOOLS ===
- remove_duplicates      : removes exact duplicate rows
- handle_missing_values  : fills or drops columns with missing data
- fix_data_types         : converts columns to correct types (numeric, boolean)
- clean_text_columns     : strips whitespace, normalizes text
- remove_outliers        : clips statistical outliers using IQR method
- standardize_dates      : converts date columns to YYYY-MM-DD format

Choose the tools needed to fix the issues above.
Respond ONLY with a valid JSON array of tool names from the list above.
Example: ["remove_duplicates", "handle_missing_values", "clean_text_columns"]
Do NOT add explanation. Only JSON."""

    response = model.generate_content(prompt)

    # Safely parse the JSON plan
    try:
        raw = str(response.text).strip()
        # Strip markdown code fences if present
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        
        json_match = re.search(r"\[.*\]", raw, re.DOTALL)
        if json_match:
            plan = json.loads(json_match.group())
        else:
            plan = ["remove_duplicates"]
                
        # Filter to only valid tool names
        plan = [p for p in plan if p in VALID_TOOLS]
    except Exception:
        # Fallback plan if LLM returns malformed JSON
        plan = ["remove_duplicates", "handle_missing_values", "fix_data_types"]

    return {"plan": plan}


# ─────────────────────────────────────────────
# NODE 3: Execute — Run the cleaning tools
# ─────────────────────────────────────────────

def execute_node(state: AgentState) -> dict:
    """
    ACTION step: Executes each planned tool on the DataFrame using Pandas.
    Covers: Unit I — Action; Unit III — Integration with external tools (Pandas)
    """
    df = pd.read_json(StringIO(state["df_json"]), orient="records")
    log = []

    for tool_name in state["plan"]:
        if tool_name in TOOL_MAP:
            try:
                df, message = TOOL_MAP[tool_name](df)
                log.append(message)
            except Exception as e:
                log.append(f"[{tool_name}] ERROR: {str(e)}")

    return {
        "df_json": df.to_json(orient="records"),
        "cleaning_log": log,  # Annotated with operator.add → auto-appended
    }


# ─────────────────────────────────────────────
# NODE 4: Reflect — Evaluate result, loop if needed
# ─────────────────────────────────────────────

def reflect_node(state: AgentState) -> dict:
    """
    REFLECTION step: LLM re-evaluates the cleaned data and decides to iterate or stop.
    Covers: Unit III — Self-improving agents and reflection loops
    """
    df = pd.read_json(StringIO(state["df_json"]), orient="records")
    profile = get_dataframe_profile(df)

    prompt = f"""You are reviewing a dataset AFTER cleaning was applied.

=== CURRENT DATASET STATE ===
{profile}

=== CLEANING STEPS ALREADY APPLIED ===
{json.dumps(state['cleaning_log'], indent=2)}

=== ITERATIONS DONE: {state['iterations']} ===

Evaluate: Are there still critical data quality issues that were NOT addressed?
- If YES and iterations < 2: respond exactly "ITERATE"
- If the data is sufficiently clean, or iterations >= 2: respond exactly "DONE"

Respond with ONLY one word: ITERATE or DONE"""

    response = model.generate_content(prompt)
    decision = str(response.text).strip().upper()
    done = ("DONE" in decision) or (state["iterations"] >= 2)

    return {
        "done": done,
        "iterations": state["iterations"] + 1,
    }


# ─────────────────────────────────────────────
# NODE 5: Report — Generate final cleaning report
# ─────────────────────────────────────────────

def report_node(state: AgentState) -> dict:
    """
    REPORT step: LLM writes a concise professional summary of what was cleaned.
    Covers: Unit III — Evaluation metrics for autonomous agents
    """
    prompt = f"""You are a data analyst writing a cleaning report for a data scientist.

=== CLEANING LOG ===
{json.dumps(state['cleaning_log'], indent=2)}

Write a professional, concise report (4-6 lines) summarizing:
1. What issues were found
2. What was fixed
3. Why this matters for downstream analysis

Keep it factual and useful. No bullet points — write in paragraphs."""

    response = model.generate_content(prompt)
    return {"report": str(response.text)}


# ─────────────────────────────────────────────
# CONDITIONAL EDGE: After reflect, loop or finish
# ─────────────────────────────────────────────

def should_continue(state: AgentState) -> str:
    """Routes back to plan for another cleaning pass, or moves to report."""
    return "report" if state["done"] else "plan"


# ─────────────────────────────────────────────
# Build & Compile the LangGraph Agent
# ─────────────────────────────────────────────

def build_agent():
    graph = StateGraph(AgentState)

    # Register nodes
    graph.add_node("analyze", analyze_node)
    graph.add_node("plan", plan_node)
    graph.add_node("execute", execute_node)
    graph.add_node("reflect", reflect_node)
    graph.add_node("report", report_node)

    # Define edges (the flow)
    graph.set_entry_point("analyze")
    graph.add_edge("analyze", "plan")
    graph.add_edge("plan", "execute")
    graph.add_edge("execute", "reflect")

    # Conditional: reflect → plan (loop) OR reflect → report (done)
    graph.add_conditional_edges(
        "reflect",
        should_continue,
        {
            "plan": "plan",
            "report": "report",
        },
    )

    graph.add_edge("report", END)

    return graph.compile()


# Compiled agent — imported by app.py
agent = build_agent()
