from hwqa import parsers as p
from tests.conftest import SAMPLES

GB = 1024**3


def test_dmidecode_counts_slots_correctly():
    # 'Volatile Size', 'Cache Size', 'Logical Size' lines must NOT be counted as slots.
    d = p.parse_dmidecode_memory(SAMPLES["dmidecode_memory"])
    assert len(d["modules"]) == 2
    assert [m["installed"] for m in d["modules"]] == [True, False]
    assert d["modules"][0]["size_bytes"] == 16 * GB
    assert d["modules"][0]["type"] == "DDR4"
    assert d["modules"][0]["part_number"] == "M471A2K43EB1-CWE"
    assert d["arrays"][0]["max_capacity_bytes"] == 64 * GB


def test_upgrade_summary_matches_assignment_example():
    s = p.memory_upgrade_summary(p.parse_dmidecode_memory(SAMPLES["dmidecode_memory"]))
    assert s["installed_total"] == "16 GB"
    assert (s["used_slots"], s["total_slots"], s["free_slots"]) == (1, 2, 1)
    assert s["max_supported"] == "64 GB"
    assert s["can_add_up_to"] == "48 GB"
    assert s["estimated_max_per_slot"] == "32 GB"
    assert s["upgradeable"] is True


def test_soldered_ram_not_upgradeable():
    text = SAMPLES["dmidecode_memory"].replace("Form Factor: SODIMM", "Form Factor: Row Of Chips")
    text = text.replace("Maximum Capacity: 64 GB", "Maximum Capacity: 16 GB")
    s = p.memory_upgrade_summary(p.parse_dmidecode_memory(text))
    assert s["soldered_modules"] == 1
    assert s["upgradeable"] is False


def test_parse_size_units():
    assert p.parse_size("16384 MB") == 16 * GB
    assert p.parse_size("8 GiB") == 8 * GB
    assert p.parse_size("No Module Installed") is None
    assert p.parse_size("Unknown") is None


def test_lscpu():
    c = p.parse_lscpu(SAMPLES["lscpu"])
    assert c["model_name"] == "12th Gen Intel(R) Core(TM) i5-1235U"
    assert c["physical_cores"] == 10 and c["logical_cpus"] == 12
    assert c["max_mhz"] == 4400
    assert "avx2" in c["notable_flags"]
    assert c["caches"]["L3"] == "12 MiB (1 instance)"


def test_lsblk_detects_nvme_hdd_and_skips_loop():
    disks = {d["name"]: d for d in p.parse_lsblk(SAMPLES["lsblk"])}
    assert set(disks) == {"sda", "nvme0n1"}                 # loop device skipped
    assert disks["nvme0n1"]["is_nvme"] and disks["nvme0n1"]["size"] == "512 GB"
    assert disks["sda"]["kind"] == "HDD (spinning disk)"    # rota given as string "1"
    assert disks["sda"]["size"] == "1.0 TB"


def test_lspci_gpus():
    devs = p.parse_lspci_mm(SAMPLES["lspci"])
    gpus = [d for d in devs if d["class"] in p.GPU_CLASSES]
    assert [g["vendor"] for g in gpus] == ["Intel Corporation", "NVIDIA Corporation"]
    assert gpus[1]["device"] == "GA107M [GeForce RTX 2050]"
    usb = next(d for d in devs if d["class"] == "USB controller")
    assert usb["vendor"] == "Intel Corporation"  # -r01 -p30 flags skipped correctly


def test_free_and_nvidia():
    f = p.parse_free(SAMPLES["free"])
    assert f["ram"]["total"]["bytes"] == 16471003136
    n = p.parse_nvidia_smi(SAMPLES["nvidia_smi"])
    assert n[0]["vram"] == "4 GB" and n[0]["driver_version"] == "550.54.14"
