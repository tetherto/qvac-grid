"""Locate recipe data; an experimental toolchain can use an isolated directory."""
import os
from pathlib import Path


def directory():
    return Path(os.environ.get('QVAC_GRID_KERNEL_SPECS_DIR',
                               Path(__file__).resolve().parents[2] / 'kernels/specs'))


def ships(entry: dict, package: str, target: str) -> bool:
    """An entry goes to its packages on its targets. "package_targets" narrows
    the targets of the packages it names, for example {"glm5_next": ["sm103"]}."""
    if entry.get("package") != package and package not in entry.get("packages", []):
        return False
    return target in entry["targets"] and target in entry.get("package_targets", {}).get(package, entry["targets"])
