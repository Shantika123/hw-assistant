"""Web demo of the Linux Hardware Q&A Assistant (Streamlit).

Run locally:   streamlit run app.py
Published on Streamlit Community Cloud, it inspects the cloud server's real hardware,
or a sample laptop when "Sample laptop" is selected.
"""

import json
import os

import streamlit as st

from hwqa import executor as ex
from hwqa.tools import ToolRunner

st.set_page_config(page_title="Linux Hardware Assistant", page_icon="🖥️", layout="centered")

# Streamlit Cloud keeps the key in Secrets, never in the code.
try:
    if "GEMINI_API_KEY" in st.secrets and not os.environ.get("GEMINI_API_KEY"):
        os.environ["GEMINI_API_KEY"] = st.secrets["GEMINI_API_KEY"]
except Exception:  # no secrets file locally
    pass
HAS_KEY = bool(os.environ.get("GEMINI_API_KEY"))

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Settings")
    source = st.radio("Hardware to inspect",
                      ["Sample laptop (16 GB, 1 of 2 slots, RTX 2050)", "This server's real hardware"],
                      help="The real-hardware option runs the allow-listed commands on the machine "
                           "hosting this page. Cloud servers hide RAM slots and GPUs, and the "
                           "assistant will say so instead of guessing.")
    modes = (["AI (Gemini)"] if HAS_KEY else []) + ["Offline (no AI, rule-based)"]
    mode = st.radio("Answer engine", modes)
    if not HAS_KEY:
        st.caption("AI mode is off because no GEMINI_API_KEY is set.")
    show_tools = st.toggle("Show tool calls", value=True)
    if st.button("Clear conversation"):
        st.session_state.pop("bot_key", None)
    st.divider()
    st.markdown("**Safety:** the AI can only call 8 read-only tools. "
                "It never runs shell commands; commands are allow-listed and run without a shell.")

simulated = source.startswith("Sample")
ex.SIMULATED.set(simulated)  # per session, set on every rerun

# ---------------------------------------------------------------- assistant per session
bot_key = (source, mode)
if st.session_state.get("bot_key") != bot_key:
    st.session_state.bot_key = bot_key
    st.session_state.messages = []
    st.session_state.tool_log = []
    runner = ToolRunner()

    def record(name, raw_args, result):
        st.session_state.tool_log.append({"tool": name, "args": raw_args or "{}", "result": result})

    if mode.startswith("AI"):
        from hwqa.agent import Agent
        st.session_state.bot = Agent("gemini", runner=runner, on_tool_call=record)
    else:
        from hwqa.offline import OfflineAssistant
        runner_run = runner.run

        def logged_run(name, args=None):  # show tool calls in offline mode too
            res = runner_run(name, args)
            record(name, json.dumps(args or {}), res)
            return res
        runner.run = logged_run
        st.session_state.bot = OfflineAssistant(runner)

# ---------------------------------------------------------------- page
st.title("🖥️ Linux Hardware Q&A Assistant")
st.caption("Ask about the CPU, RAM, storage, GPU, battery or network. "
           "Answers come only from real system data, never from guesses.")
if simulated:
    st.info("Sample laptop mode: commands return a saved laptop's real output.", icon="🧪")

if not st.session_state.messages:
    st.markdown("**Try:**")
    cols = st.columns(2)
    examples = ["Can I add more RAM, and how much?", "Is my SSD NVMe?",
                "What CPU do I have?", "and what about the GPU?"]
    for i, ex_q in enumerate(examples):
        if cols[i % 2].button(ex_q, use_container_width=True):
            st.session_state.pending = ex_q
            st.rerun()

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if show_tools and m.get("tools"):
            with st.expander(f"Tool calls ({len(m['tools'])})"):
                for t in m["tools"]:
                    st.markdown(f"`{t['tool']}({t['args']})`")
                    st.json(t["result"], expanded=False)

question = st.chat_input("Ask about this machine's hardware…") or st.session_state.pop("pending", None)
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    start = len(st.session_state.tool_log)
    with st.spinner("Checking the hardware…"):
        try:
            answer = st.session_state.bot.ask(question)
        except Exception as exc:
            answer = f"Sorry, the request failed: {exc}"
    st.session_state.messages.append({"role": "assistant", "content": answer,
                                      "tools": st.session_state.tool_log[start:]})
    st.rerun()
