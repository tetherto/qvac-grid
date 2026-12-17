"""Replay pinned image/NEXTN requests against an already running native server."""
import json
import os
from pathlib import Path
import sys
import urllib.request


def output_ids(response):
    return response.get("output_ids") or [
        item[1] for item in response.get("meta_info", {}).get("output_token_logprobs", [])
    ]


def main():
    url = os.environ.get("QVAC_GRID_TEST_IMAGE_SPEC_URL")
    fixture = os.environ.get("QVAC_GRID_TEST_IMAGE_SPEC_FIXTURE")
    output = os.environ.get("QVAC_GRID_TEST_IMAGE_SPEC_RESULT")
    if not url or not fixture or not Path(fixture).is_file() or not output:
        print("QVAC_GRID_TEST_SKIPPED: image/NEXTN server, pin fixture and result path required")
        return 77

    def request(path, body=None):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(url.rstrip("/") + path, data,
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=900) as response:
            payload = response.read()
        try:
            return json.loads(payload)
        except ValueError:
            return payload.decode()

    info = request("/server_info")
    if info.get("speculative_algorithm") not in ("EAGLE", "NEXTN"):
        raise RuntimeError("image speculation test requires an EAGLE/NEXTN server")
    cases = json.loads(Path(fixture).read_text())["cases"]
    if not cases:
        raise ValueError("empty pinned image speculation fixture")
    records = []
    for case in cases:
        if not case["request"].get("image_data"):
            raise ValueError("image speculation case has no image input")
        request("/flush_cache", {})
        actual = request("/generate", case["request"])
        expected = case["response"]
        rows = actual if isinstance(actual, list) else [actual]
        reference = expected if isinstance(expected, list) else [expected]
        exact = len(rows) == len(reference) and all(
            output_ids(a) and output_ids(a) == output_ids(b)
            for a, b in zip(rows, reference)
        )
        records.append(dict(name=case["name"], exact=exact, response=actual))
        Path(output).write_text(json.dumps(records, indent=2) + "\n")
        if not exact:
            raise RuntimeError("image/NEXTN token mismatch: " + case["name"])
    print("PASS image/NEXTN literal token parity: " + str(len(cases)) + " cases")
    return 0


if __name__ == "__main__":
    sys.exit(main())
