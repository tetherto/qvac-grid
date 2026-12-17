"""The SGLang commit the kernels are built from.

cmake/QvacGridDependencies.cmake sets it once, as QVAC_GRID_DEP_SGLANG_COMMIT.
Tools and tests that read SGLang sources, compare against SGLang or check a
recorded file's provenance import SGLANG_COMMIT from here.
"""

import re
from pathlib import Path

DEPENDENCIES = Path(__file__).resolve().parents[1] / "cmake" / "QvacGridDependencies.cmake"


def read_sglang_commit(path=DEPENDENCIES):
    found = re.findall(r'^set\(QVAC_GRID_DEP_SGLANG_COMMIT "([0-9a-f]{40})"\)$',
                       Path(path).read_text(), re.MULTILINE)
    if len(found) != 1:
        raise RuntimeError(f"{path} must set QVAC_GRID_DEP_SGLANG_COMMIT to one full commit")
    return found[0]


SGLANG_COMMIT = read_sglang_commit()
