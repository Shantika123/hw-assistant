"""End-to-end tests on the simulated laptop: offline mode and the LLM tool-calling loop."""

import json
from types import SimpleNamespace as NS

from hwqa.agent import Agent
from hwqa.offline import OfflineAssistant
from hwqa.tools import ToolRunner


# ---------------------------------------------------------------- offline mode
def test_offline_ram_upgrade_answer(laptop):
    a = OfflineAssistant(ToolRunner()).ask("Can I add more RAM, and how much?")
    assert "16 GB" in a and "1 of 2 slots" in a and "64 GB" in a and "48 GB" in a


def test_offline_follow_up_uses_context(laptop):
    bot = OfflineAssistant(ToolRunner())
    bot.ask("What CPU do I have?")
    assert "4.40 GHz" in bot.ask("how fast is it?")
    assert "RTX 2050" in bot.ask("and what about the GPU?")


def test_offline_nvme(laptop):
    assert "nvme0n1 is NVMe" in OfflineAssistant(ToolRunner()).ask("Is my SSD NVMe?")


def test_offline_says_i_dont_know_without_root(laptop_no_root):
    a = OfflineAssistant(ToolRunner()).ask("Can I upgrade my RAM?")
    assert "can't tell you about slots" in a and "sudo" in a


# ---------------------------------------------------------------- LLM loop (fake model)
class FakeLLM:
    """Scripted model: each create() call returns the next planned message."""

    def __init__(self, script):
        self.script, self.calls = list(script), []
        self.chat = NS(completions=NS(create=self.create))

    def create(self, **kw):
        self.calls.append(kw)
        return NS(choices=[NS(message=self.script.pop(0))])


def tool_msg(name, args="{}", cid="c1"):
    call = NS(id=cid, type="function", function=NS(name=name, arguments=args))
    return NS(content=None, tool_calls=[call],
              model_dump=lambda **_: {"role": "assistant", "tool_calls": [
                  {"id": cid, "type": "function", "function": {"name": name, "arguments": args}}]})


def text_msg(text):
    return NS(content=text, tool_calls=None)


def test_agent_calls_tool_and_feeds_json_back(laptop):
    llm = FakeLLM([tool_msg("get_memory_info"), text_msg("You have 16 GB in 1 of 2 slots.")])
    agent = Agent(client=llm, runner=ToolRunner())
    assert agent.ask("Can I add more RAM?") == "You have 16 GB in 1 of 2 slots."
    second_call_msgs = llm.calls[1]["messages"]
    tool_reply = json.loads(second_call_msgs[-1]["content"])
    assert tool_reply["upgrade"]["can_add_up_to"] == "48 GB"
    assert llm.calls[0]["temperature"] == 0
    assert {t["function"]["name"] for t in llm.calls[0]["tools"]} >= {"get_memory_info", "get_gpu_info"}


def test_agent_rejects_malicious_tool_call(laptop):
    llm = FakeLLM([tool_msg("run_shell", '{"cmd": "rm -rf /"}'), text_msg("I can't do that.")])
    Agent(client=llm, runner=ToolRunner()).ask("delete everything")
    tool_reply = json.loads(llm.calls[1]["messages"][-1]["content"])
    assert "rejected" in tool_reply["error"]


def test_agent_keeps_history_for_follow_ups(laptop):
    llm = FakeLLM([tool_msg("get_memory_info"), text_msg("16 GB."),
                   tool_msg("get_gpu_info", cid="c2"), text_msg("RTX 2050.")])
    agent = Agent(client=llm, runner=ToolRunner())
    agent.ask("How much RAM?")
    agent.ask("and what about the GPU?")
    roles = [m["role"] for m in llm.calls[-1]["messages"]]
    assert roles[:5] == ["system", "user", "assistant", "tool", "assistant"]  # turn 1 kept
    assert "and what about the GPU?" in [m.get("content") for m in llm.calls[-1]["messages"]]
