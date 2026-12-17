#!/usr/bin/env python3
"""Package ABI identity selects P counters or shared epochs; an unknown source ABI fails."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("car_config", ROOT / "tools/aot/custom_all_reduce_v2_config.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class WorkspaceABI(unittest.TestCase):
    def test_source_selects_abi(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = root / module.CONFIG
            config.parent.mkdir(parents=True)
            config.write_text('''from types import SimpleNamespace as R
def _get_all_reduce_configs():
    h = R(one_shot_push_threshold=1024, two_shot_push_threshold=0,
          one_shot_pull_threshold=4096, two_shot_pull_threshold=8192,
          mc=R(min_bytes=0, max_bytes=0))
    return {2: R(graph=h, eager=h, num_push_blocks=4, num_pull_blocks=8, num_mc_blocks=None)}
''')
            registry = root / "python/sglang/kernels/jit/csrc/distributed/registry.cuh"
            registry.parent.mkdir(parents=True)
            registry.write_text("refl::init<uint32_t, uint32_t, Tensors, TensorView, intptr_t, uint32_t>()")
            # Without the shared-epoch workspace no table is written.
            with self.assertRaisesRegex(SystemExit, "shared_epoch_v1"):
                module.build_table(root, "sm90")
            (config.parent.parent / "symm_workspace.py").write_text("# shared workspace\n")
            self.assertEqual(module.build_table(root, "sm90")["workspace_abi"], "shared_epoch_v1")
            registry.write_text("unknown constructor")
            with self.assertRaisesRegex(SystemExit, "PushPlane constructor ABI"):
                module.build_table(root, "sm90")


if __name__ == "__main__":
    unittest.main()
