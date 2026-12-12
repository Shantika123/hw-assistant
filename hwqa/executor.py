"""Safe execution layer.

This is the ONLY module that touches the operating system. Rules:

1. The LLM never sends command strings. It picks a tool name, and tools ask this
   module for a command by *key* (e.g. "lscpu"). Unknown keys are rejected.
2. Every command is a fixed argv list. It runs with shell=False, so ; && | $()
   have no meaning. Binaries are resolved only from trusted system directories,
   so a fake `lscpu` placed in the user's PATH is never used.
3. Commands run with a clean environment (LC_ALL=C so output is always English
   and parsable), no stdin, a timeout, and an output size cap.
4. Commands that need root are run through `sudo -n` (non-interactive). If no
   sudoers rule exists, sudo fails immediately instead of hanging on a password
   prompt, and we report a clear "permission" error so tools can fall back.
5. File reads are limited to /proc, /sys and /etc/os-release.
"""

from __future__ import annotations

import contextvars
import os
import shutil
import subprocess
from dataclasses import dataclass, field

TRUSTED_DIRS = ["/usr/bin", "/usr/sbin", "/bin", "/sbin"]
TRUSTED_PATH = ":".join(TRUSTED_DIRS)
SAFE_ENV = {"PATH": TRUSTED_PATH, "LC_ALL": "C", "LANG": "C"}
DEFAULT_TIMEOUT = 5
MAX_OUTPUT_BYTES = 1_000_000

# When True (per thread/session), allow-listed commands return a sample laptop's saved
# output instead of running. Used by --simulate and the web demo.
SIMULATED: contextvars.ContextVar[bool] = contextvars.ContextVar("hwqa_simulated", default=False)


@dataclass(frozen=True)
class CommandSpec:
    binary: str
    args: tuple[str, ...] = ()
    needs_root: bool = False
    description: str = ""


# The complete allow-list. Every entry is read-only.
ALLOWED_COMMANDS: dict[str, CommandSpec] = {
    "lscpu": CommandSpec("lscpu", (), description="CPU model, cores, caches"),
    "free": CommandSpec("free", ("-b",), description="RAM / swap usage in bytes"),
    "lsblk": CommandSpec(
        "lsblk",
        ("-J", "-b", "-o", "NAME,SIZE,TYPE,MODEL,ROTA,TRAN,MOUNTPOINT,FSTYPE"),
        description="Disks and partitions as JSON",
    ),
    "lspci": CommandSpec("lspci", ("-mm",), description="PCI devices (GPU, Wi-Fi, ...)"),
    "nvidia_smi": CommandSpec(
        "nvidia-smi",
        ("--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"),
        description="NVIDIA GPU name / VRAM / driver",
    ),
    "dmidecode_memory": CommandSpec(
        "dmidecode", ("-t", "memory"), needs_root=True,
        description="RAM slots, module sizes, max capacity (needs root)",
    ),
}

ALLOWED_READ_PREFIXES = ("/proc/", "/sys/")
ALLOWED_READ_FILES = ("/etc/os-release", "/usr/lib/os-release")


@dataclass
class CommandResult:
    ok: bool
    stdout: str = ""
    stderr: str = ""
    error_kind: str | None = None  # missing | permission | timeout | failed | rejected
    command: list[str] = field(default_factory=list)

    def error_message(self) -> str:
        return {
            "missing": "the required program is not installed",
            "permission": "root permission is needed and no password-free sudo rule is set up",
            "timeout": "the command took too long",
            "rejected": "the command is not on the allow-list",
        }.get(self.error_kind or "", (self.stderr.strip() or "the command failed")[:300])


def resolve_binary(name: str) -> str | None:
    """Find a binary only inside trusted system directories."""
    return shutil.which(name, path=TRUSTED_PATH)


def is_root() -> bool:
    return os.geteuid() == 0


def available_commands() -> dict[str, bool]:
    if SIMULATED.get():
        return {key: True for key in ALLOWED_COMMANDS}
    return {key: resolve_binary(spec.binary) is not None for key, spec in ALLOWED_COMMANDS.items()}


def run_command(key: str, timeout: int = DEFAULT_TIMEOUT) -> CommandResult:
    spec = ALLOWED_COMMANDS.get(key)
    if spec is None:
        return CommandResult(False, error_kind="rejected", stderr=f"'{key}' is not allow-listed")
    if SIMULATED.get():
        from .simulate import sample_output
        return CommandResult(True, sample_output(key), command=[spec.binary, *spec.args])

    path = resolve_binary(spec.binary)
    if path is None:
        return CommandResult(False, error_kind="missing")

    argv = [path, *spec.args]
    if spec.needs_root and not is_root():
        sudo = resolve_binary("sudo")
        if sudo is None:
            return CommandResult(False, error_kind="permission", command=argv)
        argv = [sudo, "-n", *argv]  # -n: never prompt, fail instead

    try:
        proc = subprocess.run(
            argv,
            shell=False,
            capture_output=True,
            stdin=subprocess.DEVNULL,
            env=SAFE_ENV,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return CommandResult(False, error_kind="timeout", command=argv)
    except OSError as exc:
        return CommandResult(False, error_kind="failed", stderr=str(exc), command=argv)

    stdout = proc.stdout[:MAX_OUTPUT_BYTES].decode("utf-8", "replace")
    stderr = proc.stderr[:10_000].decode("utf-8", "replace")
    if proc.returncode != 0:
        low = stderr.lower()
        perm = ("password is required" in low or "not allowed" in low
                or "permission denied" in low or "not in the sudoers" in low)
        return CommandResult(False, stdout, stderr, "permission" if perm else "failed", argv)
    return CommandResult(True, stdout, stderr, None, argv)


def read_file(path: str, max_bytes: int = 200_000) -> str | None:
    """Read a small text file from /proc, /sys or os-release. Returns None if unavailable."""
    real = os.path.realpath(path)
    allowed = real in ALLOWED_READ_FILES or any(real.startswith(p) for p in ALLOWED_READ_PREFIXES)
    if not allowed:
        raise PermissionError(f"Reading {path} is not allowed")
    try:
        with open(real, "r", encoding="utf-8", errors="replace") as fh:
            return fh.read(max_bytes).strip()
    except OSError:
        return None


def list_dir(path: str) -> list[str]:
    real = os.path.realpath(path)
    if not any(real.startswith(p) for p in ALLOWED_READ_PREFIXES):
        raise PermissionError(f"Listing {path} is not allowed")
    try:
        return sorted(os.listdir(real))
    except OSError:
        return []
