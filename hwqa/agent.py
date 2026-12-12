"""LLM agent: decides which tools to call, then answers ONLY from tool results.

Works with any OpenAI-compatible endpoint, so one code path covers:
  * gemini  - Google Gemini (free API key from aistudio.google.com)   [default]
  * ollama  - fully local model, no data leaves the laptop
  * groq / openai - other hosted options
"""

from __future__ import annotations

import json
import os

from .tools import ToolError, ToolRunner

PROVIDERS = {
    "gemini": {"base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
               "key_env": "GEMINI_API_KEY", "model": "gemini-3.8-flash"},
    "ollama": {"base_url": "http://localhost:11434/v1", "key_env": None, "model": "qwen2.5:7b"},
    "groq": {"base_url": "https://api.groq.com/openai/v1", "key_env": "GROQ_API_KEY",
             "model": "llama-3.3-70b-versatile"},
    "openai": {"base_url": None, "key_env": "OPENAI_API_KEY", "model": "gpt-4o-mini"},
}

SYSTEM_PROMPT = """You are a hardware assistant running on the user's own Linux computer.
You answer questions about THIS machine's hardware.

Rules:
1. Never guess hardware facts. Always call a tool to get them. Hardware facts may only come
   from tool results in this conversation (earlier results can be reused for follow-ups).
2. Use the numbers exactly as the tools give them. Do not do your own arithmetic when a tool
   already provides the computed value (e.g. upgrade.can_add_up_to).
3. If a tool result lists a field under "unavailable", or the data is missing, say plainly that
   you could not determine it, give the reason from the tool, and the fix if one is given.
   Never fill the gap with typical values for similar laptops.
   Do not state anything about THIS machine that no tool reported (e.g. whether a part is
   soldered or upgradeable). If general background knowledge helps, label it clearly as
   general (e.g. "In most laptops, ...") and keep it to one sentence.
4. Mention important caveats from the tool "notes" (e.g. max capacity comes from firmware).
5. Answer in plain, friendly language, short (2-6 sentences) unless asked for detail.
   Use GB, not bytes.
6. For follow-ups like "and the GPU?", resolve what "it"/"that" refers to from the conversation.
7. You cannot change any settings or run any other commands. If asked to modify the system,
   explain you are read-only.
8. If the question is not about this computer's hardware, briefly say that is outside what you do.
"""

MAX_TOOL_ROUNDS = 6
MAX_HISTORY_TURNS = 10


class Agent:
    def __init__(self, provider: str = "gemini", model: str | None = None, runner: ToolRunner | None = None,
                 client=None, on_tool_call=None):
        self.runner = runner or ToolRunner()
        self.on_tool_call = on_tool_call
        cfg = PROVIDERS[provider]
        self.model = model or os.environ.get("HWQA_MODEL") or cfg["model"]
        if client is None:
            from openai import OpenAI  # imported lazily so offline mode needs no extra package
            key = os.environ.get(cfg["key_env"]) if cfg["key_env"] else "ollama"
            if not key:
                raise RuntimeError(f"Set the {cfg['key_env']} environment variable "
                                   f"(or run with --offline).")
            client = OpenAI(api_key=key, base_url=cfg["base_url"], timeout=60)
        self.client = client
        self.turns: list[list[dict]] = []  # each turn = all messages it produced

    def _messages(self) -> list[dict]:
        msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
        for turn in self.turns[-MAX_HISTORY_TURNS:]:  # trim whole turns so tool calls stay paired
            msgs.extend(turn)
        return msgs

    def ask(self, question: str) -> str:
        turn: list[dict] = [{"role": "user", "content": question}]
        self.turns.append(turn)
        for _ in range(MAX_TOOL_ROUNDS):
            resp = self.client.chat.completions.create(
                model=self.model, messages=self._messages(), tools=self.runner.schemas(),
                tool_choice="auto", temperature=0)
            msg = resp.choices[0].message
            if not msg.tool_calls:
                answer = (msg.content or "").strip() or "Sorry, I could not produce an answer."
                turn.append({"role": "assistant", "content": answer})
                return answer
            # Keep the assistant message as returned (Gemini 3 needs its thought signatures back).
            turn.append(msg.model_dump(exclude_none=True))
            for call in msg.tool_calls:
                turn.append({"role": "tool", "tool_call_id": call.id,
                             "content": self._run_tool(call.function.name, call.function.arguments)})
        answer = "Sorry, I could not finish gathering the information needed to answer that."
        turn.append({"role": "assistant", "content": answer})
        return answer

    def _run_tool(self, name: str, raw_args: str | None) -> str:
        try:
            args = json.loads(raw_args) if raw_args else {}
            result = self.runner.run(name, args)
        except (ToolError, json.JSONDecodeError) as exc:
            result = {"error": f"Tool call rejected: {exc}"}
        if self.on_tool_call:
            self.on_tool_call(name, raw_args, result)
        return json.dumps(result, default=str)

    def reset(self):
        self.turns.clear()
        self.runner.cache.clear()
