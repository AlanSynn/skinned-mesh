from __future__ import annotations

import subprocess
import time
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class CommandResult:
    return_code: int
    stdout: str
    stderr: str
    elapsed_sec: float


def run_command(cmd: list[str], cwd: str, timeout_sec: int) -> CommandResult:
    start = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=cwd,
        check=False,
        capture_output=True,
        text=True,
        timeout=timeout_sec,
    )
    elapsed = time.perf_counter() - start
    return CommandResult(
        return_code=proc.returncode,
        stdout=proc.stdout,
        stderr=proc.stderr,
        elapsed_sec=elapsed,
    )


def ensure_exists(path: str) -> bool:
    return Path(path).exists()


def python_has_modules(
    python_bin: str,
    modules: tuple[str, ...],
    cwd: str,
    timeout_sec: int = 20,
) -> tuple[bool, str]:
    if not Path(python_bin).exists():
        return (False, f"python binary not found: {python_bin}")
    quoted = ", ".join(repr(m) for m in modules)
    script = (
        "import importlib.util\n"
        f"mods=[{quoted}]\n"
        "missing=[m for m in mods if importlib.util.find_spec(m) is None]\n"
        "print(','.join(missing))\n"
    )
    try:
        res = run_command([python_bin, "-c", script], cwd=cwd, timeout_sec=timeout_sec)
    except subprocess.TimeoutExpired:
        return (False, "python module check timed out")
    if res.return_code != 0:
        return (False, res.stderr.strip() or res.stdout.strip() or "module check failed")
    missing = res.stdout.strip()
    if missing == "":
        return (True, "")
    return (False, f"missing modules: {missing}")
