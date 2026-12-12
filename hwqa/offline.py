"""Offline mode: no LLM at all.

A keyword router picks the tool(s) and fixed templates turn the JSON into sentences.
It is less flexible than the LLM, but it is 100% deterministic, works with no internet
or API key, and is a useful baseline to compare the LLM against.
"""

from __future__ import annotations

import re

from .tools import ToolRunner

TOPICS = {
    "memory": r"\b(ram|memory|memories|dimm|slots?|upgrade)\b",
    "gpu": r"\b(gpu|graphics|video card|vram|nvidia|radeon|cuda)\b",
    "storage": r"\b(ssd|nvme|disk|disks|drive|drives|storage|hdd|hard drive)\b",
    "cpu": r"\b(cpu|processor|cores?|threads?|ghz|mhz|avx2?|clock)\b",
    "battery": r"\b(battery|charge|charging)\b",
    "network": r"\b(wi-?fi|wifi|wireless|ethernet|network|lan)\b",
    "system": r"\b(model|laptop|brand|bios|manufacturer|os|distro|kernel|linux version)\b",
}


def detect_topics(q: str) -> list[str]:
    q = q.lower()
    found = [t for t, rx in TOPICS.items() if re.search(rx, q)]
    # "What's my CPU model?" is about the CPU, not the laptop model.
    if len(found) > 1 and "system" in found and not re.search(r"laptop|bios|kernel|distro|\bos\b|brand", q):
        found.remove("system")
    return found


class OfflineAssistant:
    def __init__(self, runner: ToolRunner | None = None):
        self.runner = runner or ToolRunner()
        self.last_topics: list[str] = []

    def ask(self, question: str) -> str:
        topics = detect_topics(question)
        if not topics:
            if self.last_topics:  # follow-up like "how fast is it?"
                topics = self.last_topics
            else:
                return ("I can answer questions about this computer's CPU, RAM, storage, GPU, "
                        "battery, network hardware and model. Try: 'How much RAM do I have?'")
        self.last_topics = topics
        return "\n\n".join(getattr(self, f"_{t}")(question) for t in topics)

    def _call(self, name, **kw):
        if name not in self.runner.available:
            return None
        return self.runner.run(name, kw)

    # ---------------------------------------------------------------- answers
    def _memory(self, q):
        d = self._call("get_memory_info")
        if d is None:
            return "I couldn't check memory on this system."
        total = (d.get("usage") or {}).get("total", {}).get("human") or d.get("usable_by_os")
        used = (d.get("usage") or {}).get("used", {}).get("human")
        up = d.get("upgrade")
        if up:
            s = (f"You have {up['installed_total']} of RAM installed, using {up['used_slots']} of "
                 f"{up['total_slots']} slots ({up['free_slots']} free)")
            if up.get("memory_type"):
                s += f", type {up['memory_type']}" + (f" at {up['module_speed']}" if up.get("module_speed") else "")
            s += "."
            if up.get("max_supported"):
                s += f" The motherboard reports a maximum of {up['max_supported']}"
                if up["upgradeable"]:
                    s += f", so you can add up to {up['can_add_up_to']} more"
                    if up.get("estimated_max_per_slot"):
                        s += f" (about {up['estimated_max_per_slot']} per slot)"
                else:
                    s += ", so it doesn't look upgradeable"
                s += "."
            for note in up.get("notes", []):
                s += f"\nNote: {note}"
            return s
        s = f"Your system has {total} of RAM" + (f" ({used} in use right now)" if used else "") + "."
        for note in d.get("notes", []):
            s += f"\nNote: {note}"
        if re.search(r"upgrade|slot|add|max", q.lower()):
            reason = next(iter(d["unavailable"].values()), "slot data is unavailable")
            s += f" I can't tell you about slots or the maximum supported RAM: {reason}"
        return s

    def _cpu(self, q):
        d = self._call("get_cpu_info") or {}
        c = d.get("cpu", {})
        if not c.get("model_name"):
            return "I couldn't determine the CPU model."
        s = f"Your CPU is {c['model_name']}"
        if c.get("physical_cores"):
            s += f" with {c['physical_cores']} physical cores and {c.get('logical_cpus')} threads"
        elif c.get("logical_cpus"):
            s += f" with {c['logical_cpus']} logical CPUs"
        s += "."
        if c.get("max_mhz"):
            s += f" Max clock speed is {c['max_mhz'] / 1000:.2f} GHz."
        if c.get("notable_flags"):
            s += f" Supported extensions include {', '.join(c['notable_flags'])}."
        for note in d.get("notes", []):
            s += f"\nNote: {note}"
        return s

    def _storage(self, q):
        d = self._call("get_storage_info") or {}
        disks = d.get("disks")
        if not disks:
            return "I couldn't find any disks. " + " ".join(d.get("unavailable", {}).values())
        parts = [f"{x['name']}: {x['size']} {x['kind']}" + (f" ({x['model']})" if x.get("model") else "")
                 for x in disks]
        s = f"You have {len(disks)} disk(s): " + "; ".join(parts) + "."
        if "nvme" in q.lower():
            nv = [x["name"] for x in disks if x["is_nvme"]]
            s += (f" Yes, {', '.join(nv)} is NVMe." if nv else " None of them is an NVMe drive.")
        return s

    def _gpu(self, q):
        d = self._call("get_gpu_info")
        if d is None:
            return "I can't check the GPU: lspci is not installed (sudo apt install pciutils)."
        nvidia = d.get("nvidia", [])
        lines = [f"{g['vendor']} {g['device']}" for g in d.get("gpus", [])
                 if not (nvidia and "NVIDIA" in (g["vendor"] or ""))]  # nvidia-smi has better detail
        for n in nvidia:
            lines.append(f"{n['name']} with {n['vram']} VRAM (driver {n['driver_version']})")
        if not lines:
            return "I couldn't find a GPU. " + " ".join(d["unavailable"].values())
        return "Graphics: " + "; ".join(lines) + "."

    def _battery(self, q):
        d = self._call("get_battery_info") or {}
        if not d.get("batteries"):
            return "No battery information: " + d.get("unavailable", {}).get("battery", "unknown")
        b = d["batteries"][0]
        s = f"Battery is at {b['charge_percent']}% ({b['status']})."
        if b.get("health_percent_of_design"):
            s += f" It holds {b['health_percent_of_design']}% of its original design capacity."
        return s

    def _network(self, q):
        d = self._call("get_network_interfaces") or {}
        ifs = [i for i in d.get("interfaces", []) if i["physical"]] or d.get("interfaces", [])
        if not ifs:
            return "I couldn't find any network interfaces."
        return "Network interfaces: " + "; ".join(
            f"{i['name']} ({'Wi-Fi' if i['wireless'] else 'wired'}, {i['state']})" for i in ifs) + "."

    def _system(self, q):
        d = self._call("get_system_info") or {}
        m, o = d.get("machine", {}), d.get("os", {})
        s = ""
        if m.get("product_name"):
            s += f"This is a {m.get('sys_vendor', '')} {m['product_name']}".strip() + ". "
        else:
            s += "I couldn't determine the laptop model. "
        s += f"It runs {o.get('name')} (kernel {o.get('kernel')})."
        if m.get("bios_version"):
            s += f" BIOS {m['bios_version']} ({m.get('bios_date')})."
        if d.get("virtualised"):
            s += " Note: this looks like a virtual machine/WSL, so some hardware is hidden."
        return s
