#!/usr/bin/env python3
"""Exercise DeepSeek scheduler cancellation through the public HTTP server."""

import argparse
import http.client
import json
import time
from urllib.parse import urlparse


def active_requests(host: str, port: int) -> int:
    connection = http.client.HTTPConnection(host, port, timeout=10)
    connection.request("GET", "/v1/loads?include=queues")
    response = connection.getresponse()
    body = json.loads(response.read())
    response.close()
    connection.close()
    if response.status != 200:
        raise AssertionError(f"loads endpoint returned {response.status}")
    return sum(load["num_running_reqs"] + load["num_waiting_reqs"]
               + load.get("queues", {}).get("grammar", 0) for load in body["loads"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", required=True)
    args = parser.parse_args()
    parsed = urlparse(args.base_url)
    if parsed.scheme != "http" or not parsed.hostname or not parsed.port:
        parser.error("--base-url must be an http URL with an explicit port")
    host, port = parsed.hostname, parsed.port
    payload = json.dumps({
        "input_ids": [9419] * 10000,
        "sampling_params": {
            "temperature": 0,
            "max_new_tokens": 1000,
            "ignore_eos": True,
        },
        "stream": True,
    })
    connection = http.client.HTTPConnection(host, port, timeout=120)
    connection.request("POST", "/generate", payload,
                       {"Content-Type": "application/json"})
    response = connection.getresponse()
    if response.status != 200:
        raise AssertionError(f"stream returned {response.status}")
    while True:
        line = response.readline()
        if not line:
            raise AssertionError("stream ended before its first token")
        if line.startswith(b"data:") and b"[DONE]" not in line:
            break
    response.close()
    connection.close()

    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        if active_requests(host, port) == 0:
            break
        time.sleep(0.1)
    else:
        raise AssertionError("cancelled stream retained an active request")

    follow_up = json.dumps({
        "input_ids": [9419] * 128,
        "sampling_params": {
            "temperature": 0,
            "max_new_tokens": 8,
            "ignore_eos": True,
        },
    })
    connection = http.client.HTTPConnection(host, port, timeout=120)
    connection.request("POST", "/generate", follow_up,
                       {"Content-Type": "application/json"})
    response = connection.getresponse()
    result = json.loads(response.read())
    connection.close()
    if response.status != 200 or len(result.get("output_ids", [])) != 8:
        raise AssertionError(f"post-cancellation reuse failed: {result}")
    print(json.dumps({"passed": True, "slot_reused": True}))


if __name__ == "__main__":
    main()
