"""Security tests: the assistant must not be talked into running anything else."""

import subprocess

import pytest

from hwqa import executor as ex
from hwqa.tools import ToolError, ToolRunner


def test_unknown_command_key_rejected():
    r = ex.run_command("rm -rf /")
    assert not r.ok and r.error_kind == "rejected"


def test_unknown_tool_rejected():
    with pytest.raises(ToolError):
        ToolRunner().run("run_shell", {"cmd": "cat /etc/shadow"})


@pytest.mark.parametrize("bad", ["sda; rm -rf /", "../../etc", "$(reboot)", "sda && ls", "a" * 50, 5])
def test_injection_in_device_argument_rejected(bad):
    with pytest.raises(ToolError):
        ToolRunner().run("get_storage_info", {"device": bad})


def test_unexpected_arguments_and_bad_enum_rejected():
    with pytest.raises(ToolError):
        ToolRunner().run("get_cpu_info", {"flags": "--all"})
    with pytest.raises(ToolError):
        ToolRunner().run("get_pci_devices", {"category": "everything; reboot"})


def test_file_reads_limited_to_proc_and_sys():
    with pytest.raises(PermissionError):
        ex.read_file("/etc/shadow")
    with pytest.raises(PermissionError):
        ex.read_file("/proc/../etc/passwd")
    with pytest.raises(PermissionError):
        ex.read_file("/home/user/.ssh/id_rsa")


def test_commands_run_without_shell_and_with_clean_env(monkeypatch):
    seen = {}

    def fake(argv, **kw):
        seen.update(kw, argv=argv)
        return subprocess.CompletedProcess(argv, 0, b"", b"")
    monkeypatch.setattr(ex.subprocess, "run", fake)
    monkeypatch.setattr(ex, "resolve_binary", lambda n: f"/usr/bin/{n}")
    ex.run_command("lscpu")
    assert seen["shell"] is False
    assert seen["env"]["LC_ALL"] == "C"
    assert seen["argv"][0] == "/usr/bin/lscpu"       # absolute path, not PATH lookup
    assert seen["stdin"] == subprocess.DEVNULL


def test_root_commands_use_noninteractive_sudo(monkeypatch):
    seen = {}

    def fake(argv, **kw):
        seen["argv"] = argv
        return subprocess.CompletedProcess(argv, 1, b"", b"sudo: a password is required\n")
    monkeypatch.setattr(ex.subprocess, "run", fake)
    monkeypatch.setattr(ex, "resolve_binary", lambda n: f"/usr/bin/{n}")
    monkeypatch.setattr(ex, "is_root", lambda: False)
    r = ex.run_command("dmidecode_memory")
    assert seen["argv"][:2] == ["/usr/bin/sudo", "-n"]
    assert r.error_kind == "permission"


def test_binaries_only_from_trusted_dirs(tmp_path, monkeypatch):
    fake = tmp_path / "lscpu"
    fake.write_text("#!/bin/sh\necho hacked\n")
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:/usr/bin")
    path = ex.resolve_binary("lscpu")
    assert path is None or not path.startswith(str(tmp_path))
