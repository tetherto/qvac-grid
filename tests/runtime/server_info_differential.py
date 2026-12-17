"""Server-info schema and HTTP information/tokenizer routes vs upstream."""
import argparse
import json
import os
import re
from pathlib import Path
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request

SCHEMA = json.loads(Path(__file__).with_name("server_info_schema.json").read_text())


def compare_keys(native, upstream):
    missing = set(upstream) - set(native)
    extra = set(native) - set(upstream)
    expected_missing = set(SCHEMA["omitted_upstream_configuration"]) | (set(upstream) & set(SCHEMA["omitted_upstream_metadata"]))
    assert missing == expected_missing, sorted(missing ^ expected_missing)
    assert extra == set(SCHEMA["native_configuration"]), sorted(extra)
    return dict(upstream_keys=len(upstream), native_keys=len(native),
                omitted_upstream=sorted(missing), native_configuration=sorted(extra))


def compare_values(native, upstream):
    """Resolved values of a default launch: every shared top-level field except
    per-launch metadata must equal the reference run's (floats to 1e-9)."""
    skip = set(SCHEMA["metadata"]) | set(SCHEMA["launch_values"])
    def same(a, b):
        if isinstance(a, float) or isinstance(b, float):
            return isinstance(a, (int, float)) and isinstance(b, (int, float)) and abs(a - b) <= 1e-9
        return a == b
    diff = {key: dict(native=native[key], upstream=upstream[key])
            for key in sorted(set(native) & set(upstream) - skip) if not same(native[key], upstream[key])}
    want = upstream["internal_states"][0].get("effective_max_running_requests_per_dp")
    got = native["internal_states"][0].get("effective_max_running_requests_per_dp")
    if got != want:
        diff["internal_states.effective_max_running_requests_per_dp"] = dict(native=got, upstream=want)
    return diff


def record(url):
    def call(path, body=None):
        headers = {"Content-Type": "application/json"}
        if key := os.environ.get("QVAC_GRID_TEST_INFO_API_KEY"):
            headers["Authorization"] = "Bearer " + key
        request = urllib.request.Request(url + path, headers=headers,
            data=None if body is None else json.dumps(body).encode())
        try:
            response = urllib.request.urlopen(request, timeout=120)
        except urllib.error.HTTPError as error:
            response = error
        with response:
            return dict(status=response.status, body=json.loads(response.read()))
    routes = {}
    for path in ("/model_info", "/server_info", "/get_server_info", "/v1/models"):
        routes[path] = call(path)
        assert routes[path]["status"] == 200, (path, routes[path])
    name = routes["/model_info"]["body"]["served_model_name"]
    routes["model"] = call("/v1/models/" + urllib.parse.quote(name, safe=""))
    routes["missing"] = call("/v1/models/AR6-unserved-model")
    for path, bodies in [("tokenize", [{"prompt": "The capital of France is"}, {"prompt": ["ab", "", "c"], "add_special_tokens": False}, {}]),
                         ("detokenize", [{"tokens": [0, 1]}, {"tokens": [[0, 1], []]}, {}])]:
        for i, body in enumerate(bodies):
            for prefix in ("/", "/v1/"):
                endpoint = prefix + path
                routes[f"{endpoint}/{i}"] = call(endpoint, body)
    for path in ("/v1/models", "model"):
        body = routes[path]["body"]
        cards = body["data"] if path == "/v1/models" else [body]
        for card in cards:
            assert isinstance(card.pop("created"), int), card
    assert routes["/server_info"] == routes["/get_server_info"], "server-info alias"
    return routes


def compare(native, upstream):
    schema = compare_keys(native["/server_info"]["body"], upstream["/server_info"]["body"])
    values = compare_values(native["/server_info"]["body"], upstream["/server_info"]["body"])
    assert not values, values
    for key in native:
        if key in ("/server_info", "/get_server_info"):
            continue
        got, want = native[key], upstream[key]
        # Existing documented C++ differences: no embedding-serving plan and
        # endpoint location in place of FastAPI's Python source frame.
        if key == "/model_info" and "embedding" in want["body"]:
            want = dict(want, body={k: v for k, v in want["body"].items() if k != "embedding"})
        if isinstance(want["body"], dict) and "message" in want["body"]:
            message = re.sub(r'\n\n  File "[^"\n]+", line [0-9]+, in [A-Za-z0-9_]+\n    (POST /[^ ]+) ',
                             r'\n\n  Endpoint: \1 ', want["body"]["message"])
            want = dict(want, body=dict(want["body"], message=message))
        assert got == want, (key, got, want)
    return dict(status="PASS", routes=len(native), schema=schema)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--schema-probe")
    p.add_argument("--write-schema", metavar="PATH",
                   help="with --schema-probe: write the schema regenerated at the checkout's revision")
    p.add_argument("--record")
    p.add_argument("--output")
    p.add_argument("--native")
    p.add_argument("--upstream")
    p.add_argument("--values", nargs=2, metavar=("NATIVE", "UPSTREAM"),
                   help="compare two raw /server_info bodies' resolved values")
    args = p.parse_args()
    if args.values:
        native, upstream = (json.loads(Path(f).read_text()) for f in args.values)
        values = compare_values(native, upstream)
        print(json.dumps(dict(status="FAIL" if values else "PASS", differences=values)))
        return 1 if values else 0
    if args.schema_probe:
        source = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
        if not source:
            print("QVAC_GRID_TEST_SKIPPED: pinned upstream source is missing")
            return 77
        revision = subprocess.check_output(["git", "-C", source, "rev-parse", "HEAD"], text=True).strip()
        assert args.write_schema or revision == SCHEMA["pin"], revision
        venv = os.environ.get("QVAC_GRID_TEST_UPSTREAM_VENV")
        if venv and Path(sys.prefix).resolve() != Path(venv).resolve():
            python = str(Path(venv) / "bin/python")
            os.execv(python, [python, *sys.argv])
        sys.path.insert(0, str(Path(source) / "python"))
        from sglang.srt.server_args import ServerArgs
        upstream = ServerArgs(model_path="dummy").resolved_dict()
        native = json.loads(subprocess.check_output([args.schema_probe, "--json"], text=True))
        for key in SCHEMA["metadata"]:
            native.pop(key)
        if args.write_schema:
            # Keep the hand-assigned categories (reason, metadata, launch
            # values); recompute every key-set list from the two key sets.
            metadata = set(SCHEMA["omitted_upstream_metadata"]) & set(upstream)
            schema = dict(SCHEMA, pin=revision,
                          omitted_upstream_configuration=sorted(set(upstream) - set(native) - metadata),
                          native_configuration=sorted(set(native) - set(upstream)),
                          omitted_upstream_metadata=sorted(metadata))
            Path(args.write_schema).write_text(json.dumps(schema, indent=2) + "\n")
            return 0
        print(json.dumps(dict(status="PASS", schema=compare_keys(native, upstream))))
    elif args.record:
        Path(args.output).write_text(json.dumps(record(args.record), indent=2) + "\n")
    else:
        native = args.native or os.environ.get("QVAC_GRID_TEST_INFO_NATIVE")
        upstream = args.upstream or os.environ.get("QVAC_GRID_TEST_INFO_UPSTREAM")
        if not native or not upstream:
            print("QVAC_GRID_TEST_SKIPPED: paired HTTP records are missing")
            return 77
        result = compare(json.loads(Path(native).read_text()), json.loads(Path(upstream).read_text()))
        print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
