"""Print a memory and disk sample every 15 seconds, for CI jobs short of memory.

Four workflow jobs start this script in the background, in the step that runs
their command and before pytest or the recorded-outputs check, and kill it
afterwards: in ``tests.yml`` the pytest legs (job ``pytest``) and the comparison
with the recorded outputs (job ``snapshots``), and in ``scheduled.yml`` the
nightly not-slow run (job ``nightly-heavy``) and the weekly slow tier (job
``weekly-slow``). The samples go to the step's live log, which is the only trace
that survives when a runner is shut down for running out of memory: post-steps
never run in that case.

Usage, from a workflow step on any runner OS::

    python scripts/ci_memory_sampler.py &

Only the standard library is used, so the script runs before any dependency is
installed.
"""

import platform
import shutil
import subprocess
import time

INTERVAL_SECONDS = 15


def mem() -> str:
    """Return one line describing memory and free disk on this runner.

    Returns
    -------
    str
        A short description whose fields depend on the operating system. Any
        failure is returned as text instead of raised, because the sampler
        must never be the reason a test leg dies.
    """
    system = platform.system()
    try:
        disk = shutil.disk_usage(".").free // 2**30
        if system == "Linux":
            fields = {}
            with open("/proc/meminfo") as handle:
                for line in handle:
                    key, value = line.split(":", 1)
                    fields[key] = int(value.split()[0]) // 1024
            used = fields["MemTotal"] - fields["MemAvailable"]
            return (
                f"used={used}MB avail={fields['MemAvailable']}MB "
                f"total={fields['MemTotal']}MB disk_free={disk}GB"
            )
        if system == "Darwin":
            out = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
            pages = {}
            for line in out.splitlines()[1:]:
                if ":" in line:
                    key, value = line.split(":", 1)
                    pages[key.strip()] = int(value.strip().rstrip("."))
            free = (
                (pages.get("Pages free", 0) + pages.get("Pages inactive", 0))
                * 16384
                // 2**20
            )
            return f"free-ish={free}MB disk_free={disk}GB"
        out = subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "$o=Get-CimInstance Win32_OperatingSystem; "
                'Write-Output "$([int]($o.FreePhysicalMemory/1024)) '
                '$([int]($o.TotalVisibleMemorySize/1024))"',
            ],
            capture_output=True,
            text=True,
        ).stdout.split()
        return f"free={out[0]}MB total={out[1]}MB disk_free={disk}GB"
    except Exception as exc:
        return f"sampler-error {exc!r}"


def main() -> None:
    """Print one sample every ``INTERVAL_SECONDS`` until the process is killed."""
    while True:
        stamp = time.strftime("%H:%M:%S", time.gmtime())
        print(f"[mem {stamp}] {mem()}", flush=True)
        time.sleep(INTERVAL_SECONDS)


if __name__ == "__main__":
    main()
