import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


spec = importlib.util.spec_from_file_location(
    "stress", Path(__file__).parents[1] / "integration/allocator_shape_stress.py")
stress = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stress)


class AllocatorShapeStressTest(unittest.TestCase):
    def setUp(self):
        self.corpus = {"plain": dict(text="Explain how a bicycle works.", input_ids=[1, 2], tokens=2)}
        self.config = dict(launch_command=["server", "--disable-radix-cache"], cycles=3,
                           output_tokens=2, gpu_ids=["GPU-example"],
                           shapes=[dict(name="single", mode="concurrent", prompts=["plain"]),
                                   dict(name="batch", mode="batch", prompts=["plain", "plain"])])
        self.response = dict(output_ids=[3, 4], meta_info=dict(prompt_tokens=2,
            completion_tokens=2, cached_tokens=0, finish_reason=dict(type="length")))
        self.memory = lambda _: {"GPU-example": dict(used_mib=100, total_mib=200)}

    def directory(self):
        # Keep scratch inside the workspace, never the platform's temporary root.
        return tempfile.TemporaryDirectory(prefix="allocator-test-", dir=Path(__file__).parents[2])

    def test_all_waves_complete_without_flush(self):
        calls = []
        def api(url, body, timeout):
            calls.append(body)
            return ([self.response] * len(body["input_ids"]) if
                    isinstance(body["input_ids"][0], list) else self.response)
        with self.directory() as directory:
            report = stress.run(self.config, "unused", self.corpus, directory, api=api, memory=self.memory)
            self.assertEqual(report["status"], "pass")
            self.assertEqual(len(report["waves"]), 6)
            self.assertEqual(len(report["memory"]), 7)
            self.assertEqual(len(calls), 6)
            self.assertTrue(all("return_logprob" not in body for body in calls))
            self.assertEqual(report["repeatability"][1]["variants_per_row"], [1, 1])
            with self.assertRaises(FileExistsError):
                stress.run(self.config, "unused", self.corpus, directory, api=api, memory=self.memory)

    def test_rejects_bad_response_and_preserves_failure(self):
        for change in ("short", "cached", "finish"):
            response = json.loads(json.dumps(self.response))
            if change == "short":
                response["output_ids"] = [3]
            elif change == "cached":
                response["meta_info"]["cached_tokens"] = 1
            else:
                response["meta_info"]["finish_reason"]["type"] = "abort"
            with self.directory() as directory, self.assertRaises(ValueError):
                try:
                    stress.run(self.config, "unused", self.corpus, directory,
                               api=lambda *args: response, memory=self.memory)
                finally:
                    report = json.loads((Path(directory) / "stress.json").read_text())
                    self.assertEqual(report["status"], "fail")
                    self.assertEqual(report["waves"][0]["responses"][0], response)

    def test_config_requires_no_radix_and_source_text(self):
        self.config["launch_command"] = ["server"]
        with self.assertRaises(ValueError):
            stress.validate_config(self.config, self.corpus)

    def test_rejects_incomplete_explicit_batch(self):
        self.config["shapes"] = [self.config["shapes"][1]]
        with self.directory() as directory, self.assertRaisesRegex(ValueError, "response count"):
            try:
                stress.run(self.config, "unused", self.corpus, directory,
                           api=lambda *args: [self.response], memory=self.memory)
            finally:
                report = json.loads((Path(directory) / "stress.json").read_text())
                self.assertEqual(report["status"], "fail")
                self.assertEqual(len(report["waves"][0]["responses"]), 1)

    def test_preserves_concurrent_request_error(self):
        self.config["shapes"][0]["prompts"] = ["plain", "plain"]
        def api(*args):
            raise RuntimeError("simulated server failure")
        with self.directory() as directory, self.assertRaisesRegex(ValueError, "concurrent requests failed"):
            try:
                stress.run(self.config, "unused", self.corpus, directory, api=api, memory=self.memory)
            finally:
                report = json.loads((Path(directory) / "stress.json").read_text())
                self.assertEqual(report["status"], "fail")
                self.assertEqual(len(report["waves"][0]["errors"]), 2)
                self.assertEqual(report["waves"][0]["responses"], [None, None])


if __name__ == "__main__":
    unittest.main()
