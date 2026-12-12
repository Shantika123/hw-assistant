"""Command-line chat interface.

Usage:
  python -m hwqa                 # Gemini (needs GEMINI_API_KEY)
  python -m hwqa --provider ollama   # fully local model
  python -m hwqa --offline       # no LLM, rule-based answers
  python -m hwqa --debug         # also show which tools ran and their JSON
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from . import executor as ex
from .tools import ToolError, ToolRunner

HELP = """Commands:
  /tools          list the tools the assistant can use
  /raw <tool>     show a tool's raw JSON (e.g. /raw get_memory_info)
  /debug          toggle showing tool calls
  /clear          forget the conversation
  /exit           quit"""


def status_banner(runner: ToolRunner, mode: str) -> str:
    cmds = ex.available_commands()
    missing = [k for k, ok in cmds.items() if not ok]
    lines = [f"Linux Hardware Assistant  [{mode}]",
             f"Tools available: {', '.join(runner.available)}"]
    if missing:
        lines.append(f"Programs not found (related answers will be limited): {', '.join(missing)}")
    if not ex.is_root():
        lines.append("Running as a normal user. Root-only data (RAM slots) uses `sudo -n` if a rule is set up.")
    lines.append("Type /help for commands, /exit to quit.")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="hwqa", description="Ask questions about this Linux machine's hardware.")
    ap.add_argument("--provider", default=os.environ.get("HWQA_PROVIDER", "gemini"),
                    choices=["gemini", "ollama", "groq", "openai"])
    ap.add_argument("--model", default=None, help="Override the model name")
    ap.add_argument("--offline", action="store_true", help="No LLM: rule-based answers only")
    ap.add_argument("--debug", action="store_true", help="Print tool calls and their JSON")
    ap.add_argument("-q", "--question", help="Ask one question and exit")
    ap.add_argument("--simulate", action="store_true",
                    help="Use a sample laptop's command output (for demos in WSL/VMs)")
    args = ap.parse_args(argv)

    if args.simulate:
        from . import simulate
        simulate.enable()
    runner = ToolRunner()
    debug = {"on": args.debug}

    def show_tool(name, raw_args, result):
        if debug["on"]:
            print(f"  [tool] {name}({raw_args or ''})")
            print("  " + json.dumps(result, default=str)[:1500])

    if args.offline:
        from .offline import OfflineAssistant
        bot = OfflineAssistant(runner)
        mode = "offline, rule-based"
    else:
        from .agent import Agent
        try:
            bot = Agent(args.provider, args.model, runner, on_tool_call=show_tool)
        except RuntimeError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 2
        mode = f"{args.provider}: {bot.model}"
    if args.simulate:
        mode += ", SIMULATED sample laptop"

    if args.question:
        print(bot.ask(args.question))
        return 0

    print(status_banner(runner, mode))
    while True:
        try:
            q = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not q:
            continue
        if q in ("/exit", "/quit", "exit", "quit"):
            return 0
        if q == "/help":
            print(HELP)
            continue
        if q == "/tools":
            for t in runner.available.values():
                print(f"  {t.name}: {t.description}")
            continue
        if q == "/debug":
            debug["on"] = not debug["on"]
            print(f"Debug {'on' if debug['on'] else 'off'}")
            continue
        if q == "/clear":
            if hasattr(bot, "reset"):
                bot.reset()
            else:
                bot.last_topics = []
            print("Conversation cleared.")
            continue
        if q.startswith("/raw"):
            name = q[4:].strip()
            try:
                print(json.dumps(runner.run(name), indent=2, default=str))
            except ToolError as exc:
                print(f"Error: {exc}")
            continue
        try:
            answer = bot.ask(q)
        except Exception as exc:  # network / API problems should not crash the chat
            answer = f"Sorry, the language model request failed: {exc}"
        print(f"\nAssistant: {answer}")


if __name__ == "__main__":
    sys.exit(main())
