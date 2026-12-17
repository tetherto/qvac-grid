"""Replay matched-history GLM image/NEXTN fixtures; token IDs are informational."""
import json
import math
import os
from pathlib import Path
import sys
import urllib.request


def main():
    url = os.environ.get("QVAC_GRID_TEST_GLM_IMAGE_SPEC_URL")
    fixture = os.environ.get("QVAC_GRID_TEST_GLM_IMAGE_SPEC_FIXTURE")
    output = os.environ.get("QVAC_GRID_TEST_GLM_IMAGE_SPEC_RESULT")
    if not url or not fixture or not Path(fixture).is_file() or not output:
        print("QVAC_GRID_TEST_SKIPPED: GLM image/NEXTN server, pin fixture and result path required")
        return 77

    def request(path, body=None):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(url.rstrip("/") + path, data,
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=1200) as response:
            if path == "/flush_cache":
                return response.read().decode()
            return json.load(response)

    info = request("/server_info")
    if info.get("speculative_algorithm") not in ("NEXTN", "EAGLE"):
        raise RuntimeError("GLM image speculation test requires NEXTN/EAGLE")
    cases = json.loads(Path(fixture).read_text())["cases"]
    if not cases:
        raise ValueError("empty GLM image speculation fixture")
    records = []
    for case in cases:
        body = case["request"]
        if not body.get("image_data"):
            raise ValueError("image speculation case has no media")
        if body.get("stream"):
            raise ValueError("HTTP fixture replay expects nonstreaming responses")
        if case.get("flush", True):
            request("/flush_cache")
        actual = request("/generate", body)
        rows = actual if isinstance(actual, list) else [actual]
        expected = case["response"]
        references = expected if isinstance(expected, list) else [expected]
        if len(rows) != len(references):
            raise RuntimeError("image request batch size differs")
        exact = []
        for row, reference in zip(rows, references):
            meta, ref = row["meta_info"], reference["meta_info"]
            if meta["prompt_tokens"] != ref["prompt_tokens"]:
                raise RuntimeError("image prompt expansion differs")
            if meta["completion_tokens"] != body["sampling_params"]["max_new_tokens"]:
                raise RuntimeError("incomplete image generation")
            if meta.get("cached_tokens", 0) != ref.get("cached_tokens", 0):
                raise RuntimeError("image prefix-cache extent differs")
            logs = meta["output_token_logprobs"]
            if len(logs) != meta["completion_tokens"] or not all(math.isfinite(x[0]) for x in logs):
                raise RuntimeError("missing or nonfinite image output logprobs")
            exact.append([x[1] for x in logs] == [x[1] for x in ref["output_token_logprobs"]])
        records.append(dict(name=case["name"], tokens_exact_informational=exact, response=actual))
        Path(output).write_text(json.dumps(records, indent=2) + "\n")
    print("PASS GLM image/NEXTN generation, prompt expansion and prefix-cache extents")
    return 0


if __name__ == "__main__":
    sys.exit(main())
