#!/usr/bin/env python3
"""Keep GLM on the shared EAGLE and speculative graph owners."""
from pathlib import Path
import re
import unittest

ROOT = Path(__file__).resolve().parents[2]


def source(path):
    text = (ROOT / path).read_text()
    return re.sub(r"//[^\n]*|/\*.*?\*/", "", text, flags=re.S)


class Ownership(unittest.TestCase):
    def test_model_never_owns_generic_workers_or_captures(self):
        for directory in ("src/models/glm5_next", "include/qvac_grid/models/glm5_next"):
            for path in (ROOT / directory).glob("*eagle*"):
                text = source(path.relative_to(ROOT))
                self.assertNotRegex(text, r"(?:unique_ptr|shared_ptr)\s*<\s*EagleWorker\s*>")
                self.assertNotRegex(text, r"(?:MultiDeviceCudaGraph|CUDAGraph)\s+\w+_")
                self.assertNotRegex(text, r"std::map\s*<")
        target = source("include/qvac_grid/models/glm5_next/glm5_next_executable_model.h")
        self.assertNotIn("verify_graphs_", target)
        worker = source("include/qvac_grid/models/glm5_next/glm5_next_tp_model_worker.h")
        self.assertNotRegex(worker, r"(?:unique_ptr|shared_ptr)\s*<[^>]*Eagle")

    def test_shared_ownership_is_installed(self):
        factory = source("src/models/glm5_next/glm5_next_executable_model.cpp")
        self.assertIn("create_worker(args, std::move(worker), std::move(eagle))", factory)
        draft = source("src/models/glm5_next/glm5_next_eagle_backend.cpp")
        self.assertIn("set_draft_worker(std::move(draft))", draft)
        self.assertNotRegex(draft, r"(?:draft_->|draft_\.)(?:prefill|draft_graph|extend_graph)")
        self.assertNotIn("Glm5NextDraftModel*", source("include/qvac_grid/models/glm5_next/glm5_next_eagle_backend.h"))
        shared = source("include/qvac_grid/speculative/eagle_worker.h")
        self.assertIn("std::unique_ptr<DraftTpModelWorker> draft_worker_", shared)
        self.assertNotIn("draft_model()", source("include/qvac_grid/model_executor/model_runner.h"))
        self.assertIn("shared.capture(", draft)
        verify = source("src/models/glm5_next/glm5_next_verify_cuda_graph.cpp")
        self.assertIn("runner.set_speculative_graph_runner", verify)
        self.assertNotRegex(verify, r"(?:MultiDeviceCudaGraph|CUDAGraph)\s+\w+_")


if __name__ == "__main__":
    unittest.main()
