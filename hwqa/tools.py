"""Hardware tools the LLM is allowed to call.

Each tool:
  * has a fixed JSON schema (the LLM can only choose from these),
  * gathers data through executor.py (allow-listed commands / file reads),
  * returns structured JSON with a `sources` list (what was actually read) and an
    `unavailable` dict that says *why* something could not be determined.
The `unavailable` field is what lets the assistant say "I don't know" honestly.
"""

from __future__ import annotations

import glob
import os
import re
import time
from dataclasses import dataclass
from typing import Any, Callable

from . import executor as ex
from . import parsers as p

ROOT_HINT = ("Run `sudo ./deploy/install-sudoers.sh` once to allow password-free, "
             "read-only access to dmidecode, then ask again.")


def _result() -> dict:
    return {"sources": [], "unavailable": {}}


# ------------------------------------------------------------------ CPU
def get_cpu_info() -> dict:
    r = _result()
    res = ex.run_command("lscpu")
    if res.ok:
        r["cpu"] = p.parse_lscpu(res.stdout)
        r["sources"].append("lscpu")
    else:
        # Fallback: /proc/cpuinfo always exists on Linux.
        text = ex.read_file("/proc/cpuinfo") or ""
        model = re.search(r"model name\s*:\s*(.+)", text)
        r["cpu"] = {"model_name": model.group(1) if model else None,
                    "logical_cpus": len(re.findall(r"^processor\s*:", text, re.M)) or None}
        r["sources"].append("/proc/cpuinfo")
        r["unavailable"]["details"] = f"lscpu failed: {res.error_message()}"
    if _in_wsl_or_vm() and not ex.SIMULATED.get():
        r["notes"] = ["Running inside a virtual machine/WSL: core and thread counts are what the VM "
                      "is given, which can differ from the physical CPU."]
    freq = ex.read_file("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq")
    if freq and freq.isdigit():
        r["cpu"]["current_mhz_cpu0"] = int(freq) // 1000
    return r


# ------------------------------------------------------------------ Memory
def get_memory_info() -> dict:
    """Installed RAM, usage, slots, and upgrade headroom."""
    r = _result()
    res = ex.run_command("free")
    if res.ok:
        r["usage"] = p.parse_free(res.stdout).get("ram")
        r["swap"] = p.parse_free(res.stdout).get("swap")
        r["sources"].append("free -b")
    meminfo = p.parse_meminfo(ex.read_file("/proc/meminfo") or "")
    if meminfo.get("MemTotal"):
        r["usable_by_os"] = p.human_bytes(meminfo["MemTotal"])
        r["sources"].append("/proc/meminfo")
        r["note_usable"] = ("'usable_by_os' is slightly lower than the installed RAM because "
                            "the firmware and integrated graphics reserve some memory.")

    if _in_wsl_or_vm() and not ex.SIMULATED.get():
        r["notes"] = ["Running inside a virtual machine/WSL: the RAM shown is only the amount given "
                      "to the VM, not the laptop's full installed RAM."]
    dmi = ex.run_command("dmidecode_memory")
    parsed = p.parse_dmidecode_memory(dmi.stdout) if dmi.ok else None
    if parsed and parsed["modules"]:
        r["sources"].append("dmidecode -t memory")
        r["modules"] = parsed["modules"]
        r["upgrade"] = p.memory_upgrade_summary(parsed)
    else:
        reason = dmi.error_message() if not dmi.ok else "dmidecode returned no memory devices"
        if dmi.error_kind == "permission":
            reason += ". " + ROOT_HINT
        elif dmi.error_kind == "missing":
            reason += " (install it with: sudo apt install dmidecode)"
        if _in_wsl_or_vm():
            reason = reason.rstrip(".") + ". Also, this looks like a virtual machine/WSL, which has no real memory slots."
        r["unavailable"]["slots_modules_max_capacity_type_speed"] = reason
    return r


# ------------------------------------------------------------------ Storage
DEVICE_RE = re.compile(r"^[a-z][a-z0-9]{1,15}$")


def get_storage_info(device: str | None = None) -> dict:
    r = _result()
    res = ex.run_command("lsblk")
    if not res.ok:
        r["unavailable"]["disks"] = f"lsblk failed: {res.error_message()}"
        return r
    disks = p.parse_lsblk(res.stdout)
    r["sources"].append("lsblk -J")
    if device:
        disks = [d for d in disks if d["name"] == device]
        if not disks:
            r["unavailable"]["device"] = f"No disk named '{device}'"
    for d in disks:
        # sysfs gives a second, independent signal for SSD vs HDD.
        rot = ex.read_file(f"/sys/block/{d['name']}/queue/rotational")
        if rot in ("0", "1"):
            d["sysfs_rotational"] = rot == "1"
    r["disks"] = disks
    return r


# ------------------------------------------------------------------ GPU
def get_gpu_info() -> dict:
    r = _result()
    res = ex.run_command("lspci")
    if res.ok:
        r["sources"].append("lspci -mm")
        r["gpus"] = [d for d in p.parse_lspci_mm(res.stdout) if d["class"] in p.GPU_CLASSES]
    else:
        r["gpus"] = []
        r["unavailable"]["pci_gpus"] = f"lspci failed: {res.error_message()}"

    nv = ex.run_command("nvidia_smi")
    if nv.ok:
        r["nvidia"] = p.parse_nvidia_smi(nv.stdout)
        r["sources"].append("nvidia-smi")

    # AMD GPUs expose VRAM size in sysfs.
    for path in sorted(glob.glob("/sys/class/drm/card[0-9]/device/mem_info_vram_total")):
        val = ex.read_file(path)
        if val and val.isdigit():
            r.setdefault("amd_vram", []).append({"card": path.split("/")[4], "vram": p.human_bytes(int(val))})
            r["sources"].append(path)

    if not r["gpus"] and not r.get("nvidia"):
        r["unavailable"]["gpu"] = "No graphics device was found in PCI data"
        if _in_wsl_or_vm():
            r["unavailable"]["gpu"] += " (this is a virtual machine/WSL, so the real GPU is hidden)"
    if r["gpus"] and not r.get("nvidia") and not r.get("amd_vram"):
        r["unavailable"]["dedicated_vram"] = ("VRAM size is not reported for this GPU "
                                              "(integrated GPUs share system RAM)")
    return r


# ------------------------------------------------------------------ Other PCI devices
PCI_CATEGORIES = {
    "network": ("Network controller", "Ethernet controller"),
    "audio": ("Audio device", "Multimedia audio controller"),
    "usb": ("USB controller",),
    "storage_controller": ("Non-Volatile memory controller", "SATA controller", "RAID bus controller"),
    "all": (),
}


def get_pci_devices(category: str = "all") -> dict:
    r = _result()
    res = ex.run_command("lspci")
    if not res.ok:
        r["unavailable"]["pci"] = f"lspci failed: {res.error_message()}"
        return r
    devs = p.parse_lspci_mm(res.stdout)
    wanted = PCI_CATEGORIES[category]
    r["devices"] = [d for d in devs if not wanted or d["class"] in wanted]
    r["sources"].append("lspci -mm")
    return r


# ------------------------------------------------------------------ System / laptop model
DMI_ID_FIELDS = ["sys_vendor", "product_name", "product_version", "board_vendor", "board_name",
                 "bios_vendor", "bios_version", "bios_date", "chassis_type"]
# Serial numbers / UUIDs are intentionally NOT read (privacy).


def get_system_info() -> dict:
    r = _result()
    dmi = {}
    for f in DMI_ID_FIELDS:
        v = ex.read_file(f"/sys/class/dmi/id/{f}")
        if v and v not in ("To Be Filled By O.E.M.", "Default string", "System Product Name"):
            dmi[f] = v
    if dmi:
        r["machine"] = dmi
        r["sources"].append("/sys/class/dmi/id")
    else:
        r["unavailable"]["machine"] = "Firmware (DMI) information is not exposed on this system"
    osr = p.parse_os_release(ex.read_file("/etc/os-release") or ex.read_file("/usr/lib/os-release") or "")
    u = os.uname()
    r["os"] = {"name": osr.get("PRETTY_NAME"), "kernel": u.release, "architecture": u.machine}
    r["virtualised"] = _in_wsl_or_vm()
    r["sources"].append("/etc/os-release + uname")
    return r


# ------------------------------------------------------------------ Battery
def get_battery_info() -> dict:
    r = _result()
    bats = []
    for path in sorted(glob.glob("/sys/class/power_supply/BAT*")):
        rd = lambda name: ex.read_file(f"{path}/{name}")  # noqa: E731
        full = rd("energy_full") or rd("charge_full")
        design = rd("energy_full_design") or rd("charge_full_design")
        health = None
        if full and design and full.isdigit() and design.isdigit() and int(design) > 0:
            health = round(100 * int(full) / int(design), 1)
        bats.append({"name": os.path.basename(path), "charge_percent": rd("capacity"),
                     "status": rd("status"), "health_percent_of_design": health,
                     "technology": rd("technology"), "manufacturer": rd("manufacturer"),
                     "model": rd("model_name"), "cycle_count": rd("cycle_count")})
    if bats:
        r["batteries"] = bats
        r["sources"].append("/sys/class/power_supply")
    else:
        r["unavailable"]["battery"] = "No battery found (desktop, VM/WSL, or battery not exposed)"
    return r


# ------------------------------------------------------------------ Network interfaces
def get_network_interfaces() -> dict:
    r = _result()
    ifaces = []
    for name in ex.list_dir("/sys/class/net"):
        if name == "lo":
            continue
        base = f"/sys/class/net/{name}"
        wireless = os.path.isdir(f"{base}/wireless") or os.path.exists(f"{base}/phy80211")
        speed = ex.read_file(f"{base}/speed")
        ifaces.append({"name": name, "wireless": wireless, "state": ex.read_file(f"{base}/operstate"),
                       "link_speed_mbps": int(speed) if speed and speed.lstrip("-").isdigit() and int(speed) > 0 else None,
                       "physical": os.path.exists(f"{base}/device")})
        # MAC / IP addresses are intentionally not collected (privacy).
    r["interfaces"] = ifaces
    r["sources"].append("/sys/class/net")
    return r


# ------------------------------------------------------------------ helpers
def _in_wsl_or_vm() -> bool:
    rel = (ex.read_file("/proc/sys/kernel/osrelease") or "").lower()
    if "microsoft" in rel or "wsl" in rel:
        return True
    cpuinfo = ex.read_file("/proc/cpuinfo") or ""
    return bool(re.search(r"^flags\s*:.*\bhypervisor\b", cpuinfo, re.M))


# ------------------------------------------------------------------ registry
@dataclass
class Tool:
    name: str
    func: Callable[..., dict]
    description: str
    parameters: dict
    ttl: float  # seconds to cache; hardware facts barely change, usage does
    commands: tuple[str, ...] = ()

    def schema(self) -> dict:
        return {"type": "function",
                "function": {"name": self.name, "description": self.description,
                             "parameters": self.parameters}}


NO_PARAMS = {"type": "object", "properties": {}, "required": []}

TOOLS: dict[str, Tool] = {t.name: t for t in [
    Tool("get_cpu_info", get_cpu_info,
         "CPU model, vendor, architecture, physical cores, threads, clock speeds (MHz), caches, "
         "virtualization support and instruction-set flags like AVX2.", NO_PARAMS, 3600, ("lscpu",)),
    Tool("get_memory_info", get_memory_info,
         "RAM: installed amount, current usage, swap, memory slots (used/free), module type/speed, "
         "maximum capacity supported by the motherboard and how much RAM can be added. "
         "Use for any RAM or upgrade question.", NO_PARAMS, 10, ("free", "dmidecode_memory")),
    Tool("get_storage_info", get_storage_info,
         "Disks: model, size, whether NVMe / SATA SSD / HDD / USB, partitions and mount points.",
         {"type": "object",
          "properties": {"device": {"type": "string",
                                    "description": "Optional disk name such as 'nvme0n1' or 'sda'. Omit for all disks."}},
          "required": []}, 300, ("lsblk",)),
    Tool("get_gpu_info", get_gpu_info,
         "Graphics cards / GPUs: integrated and dedicated, vendor, model, VRAM and NVIDIA driver if available.",
         NO_PARAMS, 3600, ("lspci", "nvidia_smi")),
    Tool("get_pci_devices", get_pci_devices,
         "List PCI hardware such as Wi-Fi/Ethernet cards, audio chips, USB and storage controllers.",
         {"type": "object",
          "properties": {"category": {"type": "string", "enum": list(PCI_CATEGORIES),
                                      "description": "Which kind of device to list."}},
          "required": []}, 3600, ("lspci",)),
    Tool("get_system_info", get_system_info,
         "Laptop maker and model, motherboard, BIOS version/date, Linux distribution, kernel and "
         "whether this is a virtual machine/WSL.", NO_PARAMS, 3600),
    Tool("get_battery_info", get_battery_info,
         "Battery charge %, charging status, battery health (capacity vs design) and cycle count.",
         NO_PARAMS, 15),
    Tool("get_network_interfaces", get_network_interfaces,
         "Network interfaces: which are Wi-Fi vs wired, link state and link speed.", NO_PARAMS, 30),
]}


class ToolError(Exception):
    pass


def validate_args(tool: Tool, args: Any) -> dict:
    """Strict validation: unknown keys, wrong types, bad enums and odd device names are rejected."""
    if args in (None, ""):
        args = {}
    if not isinstance(args, dict):
        raise ToolError("Arguments must be a JSON object")
    props = tool.parameters.get("properties", {})
    extra = set(args) - set(props)
    if extra:
        raise ToolError(f"Unknown argument(s): {sorted(extra)}")
    clean = {}
    for key, val in args.items():
        if val is None:
            continue
        spec = props[key]
        if spec.get("type") == "string" and not isinstance(val, str):
            raise ToolError(f"'{key}' must be a string")
        if "enum" in spec and val not in spec["enum"]:
            raise ToolError(f"'{key}' must be one of {spec['enum']}")
        if key == "device" and not DEVICE_RE.match(val):
            raise ToolError("Invalid device name")
        clean[key] = val
    return clean


class ToolRunner:
    """Runs tools by name with validation + a per-session cache (used for follow-ups)."""

    def __init__(self):
        self.cache: dict[str, tuple[float, dict]] = {}
        self.log: list[dict] = []
        self.available = self._discover()

    @staticmethod
    def _discover() -> dict[str, Tool]:
        """Only expose tools whose commands exist (or that only read /proc & /sys)."""
        cmds = ex.available_commands()
        out = {}
        for name, tool in TOOLS.items():
            # A tool is usable if it needs no commands, or at least one primary command exists.
            if not tool.commands or any(cmds.get(c) for c in tool.commands) or name in ("get_cpu_info", "get_memory_info"):
                out[name] = tool  # cpu/memory have /proc fallbacks
        return out

    def schemas(self) -> list[dict]:
        return [t.schema() for t in self.available.values()]

    def run(self, name: str, args: Any = None) -> dict:
        tool = self.available.get(name)
        if tool is None:
            raise ToolError(f"Tool '{name}' is not allowed or not available on this system")
        clean = validate_args(tool, args)
        key = f"{name}:{sorted(clean.items())}"
        hit = self.cache.get(key)
        if hit and time.time() - hit[0] < tool.ttl:
            self.log.append({"tool": name, "args": clean, "cached": True})
            return hit[1]
        result = tool.func(**clean)
        self.cache[key] = (time.time(), result)
        self.log.append({"tool": name, "args": clean, "cached": False})
        return result
