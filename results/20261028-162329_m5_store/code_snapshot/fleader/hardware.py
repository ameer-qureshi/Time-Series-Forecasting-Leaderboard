"""Record the machine a benchmark runs on, so every runtime can be traced back to its hardware."""

import json
import platform
import subprocess
from importlib.metadata import PackageNotFoundError, version

import psutil
import torch

# pip names (not import names) of the libraries whose versions affect results or runtime
TRACKED_LIBRARIES = ["torch", "statsforecast", "mlforecast", "lightgbm", "chronos-forecasting"]

BYTES_PER_GB = 1024**3  # same convention as Windows Task Manager


def get_cpu_name() -> str:
    """CPU marketing name, e.g. '11th Gen Intel(R) Core(TM) i7-...'.

    platform.processor() only returns a family code on Windows, so we ask Windows directly.
    """
    if platform.system() != "Windows":
        return platform.processor() or "unknown"
    result = subprocess.run(
        ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
        capture_output=True,
        text=True,
    )
    return result.stdout.strip() or "unknown"


def is_on_ac_power() -> bool | None:
    """True if plugged in, False on battery, None if the machine has no battery (e.g. a desktop)."""
    battery = psutil.sensors_battery()
    if battery is None:
        return None
    return battery.power_plugged


def get_library_versions() -> dict[str, str]:
    versions = {}
    for name in TRACKED_LIBRARIES:
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = "not installed"
    return versions


def get_hardware_info() -> dict:
    """Snapshot of the machine and environment, saved next to every benchmark run."""
    memory = psutil.virtual_memory()
    return {
        "os": platform.platform(),
        "cpu": get_cpu_name(),
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_cores": psutil.cpu_count(logical=True),
        "ram_total_gb": round(memory.total / BYTES_PER_GB, 1),
        # changes from minute to minute: low free RAM at start of a run can slow every model down
        "ram_available_gb": round(memory.available / BYTES_PER_GB, 1),
        "on_ac_power": is_on_ac_power(),
        "python_version": platform.python_version(),
        "library_versions": get_library_versions(),
        "torch_threads": torch.get_num_threads(),
    }


if __name__ == "__main__":
    print(json.dumps(get_hardware_info(), indent=2))
