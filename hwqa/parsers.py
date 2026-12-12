"""Pure functions: raw command text -> structured Python dicts.

They never run commands, so they are easy to unit-test with saved sample output
(see tests/). Sizes are always normalised to bytes plus a human-readable string.
"""

from __future__ import annotations

import json
import re
import shlex

UNITS = {"B": 1, "KB": 1024, "MB": 1024**2, "GB": 1024**3, "TB": 1024**4,
         "KIB": 1024, "MIB": 1024**2, "GIB": 1024**3, "TIB": 1024**4}


def human_bytes(n: int | float | None) -> str | None:
    if n is None:
        return None
    n = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024 or unit == "TB":
            return f"{n:.0f} {unit}" if unit == "B" or n == int(n) else f"{n:.1f} {unit}"
        n /= 1024
    return None


def human_disk(n: int | None) -> str | None:
    """Disks are sold in decimal units (a '512 GB' SSD is 512e9 bytes)."""
    if n is None:
        return None
    for unit, size in (("TB", 1e12), ("GB", 1e9), ("MB", 1e6)):
        if n >= size:
            return f"{n / size:.0f} {unit}" if n / size >= 10 else f"{n / size:.1f} {unit}"
    return f"{n} B"


def parse_size(text: str | None) -> int | None:
    """'16 GB' / '16384 MB' / '64 GiB' -> bytes. Returns None for 'No Module Installed' etc."""
    if not text:
        return None
    m = re.match(r"^\s*([\d.]+)\s*([KMGT]i?B|B)\b", text.strip(), re.IGNORECASE)
    if not m:
        return None
    return int(float(m.group(1)) * UNITS[m.group(2).upper()])


# ---------------------------------------------------------------- lscpu
def parse_lscpu(text: str) -> dict:
    raw: dict[str, str] = {}
    for line in text.splitlines():
        if ":" in line:
            key, val = line.split(":", 1)
            key = key.strip()
            if key and key not in raw:  # first occurrence wins (some lscpu versions repeat headers)
                raw[key] = val.strip()

    def num(key):
        try:
            return int(raw[key])
        except (KeyError, ValueError):
            return None

    def fnum(key):
        try:
            return round(float(raw[key]))
        except (KeyError, ValueError):
            return None

    sockets = num("Socket(s)") or 1
    cores_per_socket = num("Core(s) per socket")
    flags = set(raw.get("Flags", "").split())
    interesting = [f for f in ("avx", "avx2", "avx512f", "aes", "sse4_2", "vmx", "svm") if f in flags]

    return {
        "model_name": raw.get("Model name"),
        "vendor": raw.get("Vendor ID"),
        "architecture": raw.get("Architecture"),
        "physical_cores": cores_per_socket * sockets if cores_per_socket else None,
        "logical_cpus": num("CPU(s)"),
        "threads_per_core": num("Thread(s) per core"),
        "sockets": sockets,
        "max_mhz": fnum("CPU max MHz"),
        "min_mhz": fnum("CPU min MHz"),
        "caches": {k.replace(" cache", ""): v for k, v in raw.items() if k.endswith(" cache")},
        "virtualization": raw.get("Virtualization"),
        "hypervisor": raw.get("Hypervisor vendor"),
        "notable_flags": interesting,
    }


# ---------------------------------------------------------------- free -b
def parse_free(text: str) -> dict:
    out: dict = {}
    header: list[str] = []
    for line in text.splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "total":
            header = parts
            continue
        if parts[0] in ("Mem:", "Swap:") and header:
            values = dict(zip(header, (int(x) for x in parts[1:])))
            name = "ram" if parts[0] == "Mem:" else "swap"
            out[name] = {k: {"bytes": v, "human": human_bytes(v)} for k, v in values.items()}
    return out


def parse_meminfo(text: str) -> dict:
    vals = {}
    for line in text.splitlines():
        m = re.match(r"(\w+):\s+(\d+)\s*kB", line)
        if m:
            vals[m.group(1)] = int(m.group(2)) * 1024
    return vals


# ---------------------------------------------------------------- lsblk -J -b
def _boolish(v) -> bool | None:
    if isinstance(v, bool):
        return v
    if v in ("1", 1):
        return True
    if v in ("0", 0):
        return False
    return None


def parse_lsblk(text: str) -> list[dict]:
    data = json.loads(text)
    disks = []
    for dev in data.get("blockdevices", []):
        name = dev.get("name", "")
        if dev.get("type") != "disk" or name.startswith(("loop", "zram", "ram")):
            continue
        size = int(dev["size"]) if dev.get("size") is not None else None
        rota = _boolish(dev.get("rota"))
        tran = (dev.get("tran") or "").lower() or None
        if tran == "nvme" or name.startswith("nvme"):
            kind = "NVMe SSD"
        elif tran == "usb":
            kind = "USB drive"
        elif name.startswith(("vd", "xvd")):
            kind = "virtual disk"
        elif name.startswith("mmcblk"):
            kind = "eMMC/SD card"
        elif rota is False:
            kind = "SATA SSD" if tran == "sata" else "SSD"
        elif rota is True:
            kind = "HDD (spinning disk)"
        else:
            kind = "unknown"
        partitions = [
            {"name": c.get("name"), "size": human_disk(int(c["size"])) if c.get("size") else None,
             "fstype": c.get("fstype"), "mountpoint": c.get("mountpoint")}
            for c in dev.get("children", []) or []
        ]
        disks.append({
            "name": name,
            "model": (dev.get("model") or "").strip() or None,
            "size_bytes": size,
            "size": human_disk(size),
            "kind": kind,
            "is_nvme": kind == "NVMe SSD",
            "rotational": rota,
            "transport": tran,
            "partitions": partitions,
        })
    return disks


# ---------------------------------------------------------------- lspci -mm
def parse_lspci_mm(text: str) -> list[dict]:
    devices = []
    for line in text.splitlines():
        try:
            parts = shlex.split(line)
        except ValueError:
            continue
        if len(parts) < 4:
            continue
        # Positional fields; option flags like -r01 / -p01 are skipped.
        fields = [p for p in parts[1:] if not re.match(r"^-[rp][0-9a-f]+$", p)]
        devices.append({
            "slot": parts[0],
            "class": fields[0] if len(fields) > 0 else None,
            "vendor": fields[1] if len(fields) > 1 else None,
            "device": fields[2] if len(fields) > 2 else None,
        })
    return devices


GPU_CLASSES = ("VGA compatible controller", "3D controller", "Display controller")


# ---------------------------------------------------------------- nvidia-smi
def parse_nvidia_smi(text: str) -> list[dict]:
    gpus = []
    for line in text.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3:
            try:
                vram = int(float(parts[1])) * 1024**2
            except ValueError:
                vram = None
            gpus.append({"name": parts[0], "vram_bytes": vram, "vram": human_bytes(vram),
                         "driver_version": parts[2]})
    return gpus


# ---------------------------------------------------------------- dmidecode -t memory
def _dmi_blocks(text: str) -> list[tuple[str, dict]]:
    """Split dmidecode output into (block title, {key: value}) pairs."""
    blocks: list[tuple[str, dict]] = []
    title, fields, in_block = None, {}, False
    for line in text.splitlines():
        if line.startswith("Handle "):
            if title:
                blocks.append((title, fields))
            title, fields, in_block = None, {}, True
            continue
        if in_block and title is None and line.strip():
            title = line.strip()
            continue
        if title and line.startswith("\t") and not line.startswith("\t\t") and ":" in line:
            key, val = line.strip().split(":", 1)
            fields[key.strip()] = val.strip()
    if title:
        blocks.append((title, fields))
    return blocks


def parse_dmidecode_memory(text: str) -> dict:
    arrays, modules = [], []
    for title, f in _dmi_blocks(text):
        if title == "Physical Memory Array":
            # Skip cache / flash arrays; keep main system memory.
            if f.get("Use", "System Memory") != "System Memory":
                continue
            arrays.append({
                "max_capacity_bytes": parse_size(f.get("Maximum Capacity")),
                "slot_count": int(f["Number Of Devices"]) if f.get("Number Of Devices", "").isdigit() else None,
                "error_correction": f.get("Error Correction Type"),
            })
        elif title == "Memory Device":
            size = parse_size(f.get("Size"))  # exact key "Size" -> not "Volatile Size" etc.
            form = f.get("Form Factor")
            locator = f.get("Locator", "")
            modules.append({
                "locator": locator or None,
                "bank": f.get("Bank Locator"),
                "installed": size is not None,
                "size_bytes": size,
                "size": human_bytes(size),
                "type": f.get("Type") if f.get("Type") not in ("Unknown", "Other") else None,
                "speed": f.get("Speed") if f.get("Speed") not in ("Unknown", None) else None,
                "configured_speed": f.get("Configured Memory Speed") or f.get("Configured Clock Speed"),
                "form_factor": form,
                "manufacturer": f.get("Manufacturer") if f.get("Manufacturer") not in ("Not Specified", "Unknown") else None,
                "part_number": (f.get("Part Number") or "").strip() or None,
                # Soldered RAM shows up as "Row Of Chips" or an onboard locator.
                "soldered": form == "Row Of Chips" or "onboard" in locator.lower(),
            })
    return {"arrays": arrays, "modules": modules}


def memory_upgrade_summary(dmi: dict) -> dict:
    """Deterministic upgrade maths, so the LLM never has to do arithmetic."""
    modules = dmi["modules"]
    max_cap = sum(a["max_capacity_bytes"] or 0 for a in dmi["arrays"]) or None
    slots = len(modules) or sum(a["slot_count"] or 0 for a in dmi["arrays"]) or None
    installed = [m for m in modules if m["installed"]]
    installed_total = sum(m["size_bytes"] for m in installed)
    free_slots = [m for m in modules if not m["installed"] and not m["soldered"]]
    soldered = [m for m in installed if m["soldered"]]
    types = sorted({m["type"] for m in installed if m["type"]})
    speeds = sorted({m["speed"] for m in installed if m["speed"]})

    s = {
        "installed_total_bytes": installed_total,
        "installed_total": human_bytes(installed_total),
        "total_slots": slots,
        "used_slots": len(installed),
        "free_slots": len(free_slots),
        "soldered_modules": len(soldered),
        "max_supported_bytes": max_cap,
        "max_supported": human_bytes(max_cap),
        "memory_type": ", ".join(types) or None,
        "module_speed": ", ".join(speeds) or None,
        "notes": [],
    }
    if max_cap:
        headroom = max(max_cap - installed_total, 0)
        s["can_add_up_to_bytes"] = headroom
        s["can_add_up_to"] = human_bytes(headroom)
        if slots:
            per_slot = max_cap // slots
            s["estimated_max_per_slot"] = human_bytes(per_slot)
            s["notes"].append("Per-slot maximum is an estimate (board maximum divided by slot count).")
        s["notes"].append("Maximum capacity comes from the firmware (DMI) and is sometimes inaccurate; "
                          "confirm with the laptop maker's spec sheet.")
        if headroom > 0 and not free_slots:
            s["notes"].append("No free slots: upgrading means replacing an existing module with a bigger one.")
    if soldered:
        s["notes"].append(f"{len(soldered)} module(s) are soldered to the board and cannot be removed.")
    s["upgradeable"] = bool(max_cap and max_cap > installed_total and (free_slots or
                            any(not m["soldered"] for m in installed)))
    return s


# ---------------------------------------------------------------- /etc/os-release
def parse_os_release(text: str) -> dict:
    out = {}
    for line in text.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip().strip('"')
    return out
