"""
Streamlit UI for Browser Multi-Agent Orchestration powered by LangGraph & MCP.
Handles UI rendering, telemetry visualization, and asynchronous graph dispatching.
"""

from __future__ import annotations

import asyncio
from contextlib import aclosing
from typing import Any

import streamlit as st

from orchestration.config import ConfigurationError, load_llm_config
from orchestration.graph import build_orchestrator_graph, stream_orchestrator_execution
from orchestration.state import WorkflowStatus

# Page configuration
st.set_page_config(
    page_title="Browser Multi-Agent Orchestrator",
    page_icon="🌐",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Sidebar: Architecture Overview and System Telemetry
with st.sidebar:
    st.markdown("### 🏛️ Agent Architecture")
    st.markdown(
        """
        * 🟣 **Supervisor** — Planner & deterministic router
        * 🔵 **Navigator** — Confirmed URL navigation
        * 🟡 **Extractor** — Read-only page snapshots
        * 🟢 **Evaluator** — Sufficiency check & report synthesis
        """
    )
    st.divider()

    st.markdown("### 💡 Example Objectives")
    sample_1 = (
        "Go to github.com/trending and extract the first 5 trending repositories "
        "with their repository names, descriptions, programming languages, and star counts."
    )
    sample_2 = "Go to quotes.toscrape.com and extract the first 3 quotes with their authors."

    if st.button("🔥 GitHub Trending Repos", width="stretch"):
        st.session_state["user_input_prompt"] = sample_1
    if st.button("💬 Quotes to Scrape", width="stretch"):
        st.session_state["user_input_prompt"] = sample_2

    st.divider()
    st.markdown("### ⚙️ Runtime Settings")
    try:
        try:
            cfg = load_llm_config(ui_secrets=st.secrets)
        except FileNotFoundError:
            cfg = load_llm_config()
    except ConfigurationError as exc:
        st.error(str(exc))
        st.stop()
    st.caption(f"**Provider:** `{cfg.provider.upper()}`")
    st.caption(f"**Model:** `{cfg.model}`")
    st.caption(f"**API Key:** `{'Configured ✅' if cfg.api_key else 'Missing ⚠️'}`")
    st.caption("**Engine:** LangGraph StateGraph (async)")


# Application Header
st.title("🌐 Browser-MCP Multi-Agent Orchestrator")
st.caption("Deterministic multi-agent web automation utilizing LangGraph state machines and Playwright MCP tool binding.")


if "compiled_graph" not in st.session_state:
    st.session_state.compiled_graph = build_orchestrator_graph()
    st.session_state.is_processing = False
    st.session_state.last_result = None

# Input area
default_prompt = st.session_state.get("user_input_prompt", "")
command_prompt = st.text_area(
    "Specify Automation Objective",
    value=default_prompt,
    placeholder="e.g., Go to github.com/trending and extract the first 3 trending repositories with their name and star count.",
    height=110,
)


async def dispatch_command(target_message: str, status_ui: Any, log_container: Any) -> dict:
    stream = stream_orchestrator_execution(
        compiled_graph=st.session_state.compiled_graph,
        user_objective=target_message,
        provider_config=cfg,
    )
    async with aclosing(stream):
        async for event in stream:
            if event["event_type"] == "terminal":
                success = event["status"] == WorkflowStatus.SUCCESS
                status_ui.update(
                    label=f"{event['status']} — {event['message']}",
                    state="complete" if success else "error",
                    expanded=not success,
                )
                return event["result"]
            message = f"{event['node_name'].title()} — {event['message']}"
            status_ui.update(label=message, state="running")
            log_container.text(message)
    raise RuntimeError("Missing terminal event")


# Execute button
execute_btn = st.button(
    "🚀 Execute Multi-Agent Workflow",
    type="primary",
    width="stretch",
    disabled=st.session_state.is_processing or not command_prompt.strip(),
)

if execute_btn:
    st.session_state.is_processing = True

    # Real-time Telemetry Display during execution
    st.markdown("### 📡 Live Execution Telemetry")
    status_box = st.status("Initializing Multi-Agent Workflow...", expanded=True)
    live_log = st.container()

    try:
        st.session_state.last_result = asyncio.run(dispatch_command(command_prompt, status_box, live_log))
    except Exception:
        st.session_state.last_result = None
        status_box.update(label="FAILED — Unable to display workflow results.", state="error")
    finally:
        st.session_state.is_processing = False

# Summary and traces rendering
if st.session_state.last_result:
    st.markdown("---")
    st.markdown("### 📋 Final Execution Summary")
    result = st.session_state.last_result
    status = result["workflow_status"]
    if status == "SUCCESS":
        st.success(status)
    elif status == "FAILED":
        st.error(status)
    else:
        st.warning(status)
    st.text(result["final_report"].removeprefix(f"### {status}").strip())
    steps = result["execution_steps"]
    if steps:
        with st.expander("🔍 Intermediate Execution Trace & Node History", expanded=False):
            st.markdown(f"**Total Steps Executed:** {len(steps)}")
            for idx, step in enumerate(steps, 1):
                st.text(
                    f"{idx}. [{step['node_name'].upper()}] {step['action']} — "
                    f"{step['status']} ({step['duration_ms']} ms)\n{step['message']}"
                )

# Quick Start info guide
if not st.session_state.last_result:
    with st.container(border=True):
        st.markdown("### 🚀 Quick Start Guide")
        st.markdown(
            """
            1. **API Credentials**: Configure the selected provider using its environment variable or local secrets.
            2. **Specify Automation Objective**: Enter your browsing instruction above or choose one of the sidebar presets.
            3. **Execute Workflow**: Click **Execute Multi-Agent Workflow** to watch the multi-agent graph stream in real time.
            """
        )
        st.markdown("#### 🤖 Specialized Agent Nodes")
        st.markdown(
            """
            * 🟣 **Supervisor (Planner):** Analyzes state, plans next steps, and routes execution conditionally.
            * 🔵 **Navigator (Actor):** Opens user-specified destinations and checks browser observations.
            * 🟡 **Extractor (Actor):** Collects attributed read-only page snapshots.
            * 🟢 **Evaluator (Summarizer):** Validates objective satisfaction and compiles final markdown reports.
            """
        )
