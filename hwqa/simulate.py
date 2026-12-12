"""Sample laptop (16 GB in 1 of 2 slots, NVMe + HDD, Intel Iris Xe + RTX 2050).

Used by `--simulate` and the web demo's "Sample laptop" mode, for places where real
RAM slots and GPUs are hidden (WSL, VMs, cloud servers). Only the output of the
allow-listed commands is replaced; parsing, tools and the LLM work exactly as normal.
"""

from pathlib import Path

from . import executor as ex

DATA = Path(__file__).parent / "sample_data"
FILES = {
    "lscpu": "lscpu.txt",
    "lsblk": "lsblk.json",
    "lspci": "lspci_mm.txt",
    "dmidecode_memory": "dmidecode_memory.txt",
}
INLINE = {
    "free": ("               total        used        free      shared  buff/cache   available\n"
             "Mem:     16471003136  5368709120  8589934592   268435456  2512359424 10737418240\n"
             "Swap:     2147483648           0  2147483648\n"),
    "nvidia_smi": "NVIDIA GeForce RTX 2050, 4096, 550.54.14\n",
}


def sample_output(key: str) -> str:
    if key in INLINE:
        return INLINE[key]
    return (DATA / FILES[key]).read_text()


def enable():
    """Turn simulation on for the current thread/context."""
    ex.SIMULATED.set(True)
