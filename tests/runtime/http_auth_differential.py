"""Pure decisions and full method/path route metadata vs pinned utils/auth.py."""
import ast
import importlib.util
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402


PIN = SGLANG_COMMIT


def main():
    source = Path(os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE", ""))
    auth = source / "python/sglang/srt/utils/auth.py"
    if not auth.is_file():
        print("QVAC_GRID_TEST_SKIPPED: upstream auth.py missing")
        return 77
    revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    assert revision == PIN, revision
    # Both oracle modules are read from the checkout: require them unmodified.
    subprocess.check_call(["git", "-C", str(source), "diff", "--quiet", PIN, "--",
                           "python/sglang/srt/utils/auth.py", "python/sglang/srt/entrypoints/http_server.py"])
    spec = importlib.util.spec_from_file_location("pinned_auth", auth)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    routes = {}
    tree = ast.parse((source / "python/sglang/srt/entrypoints/http_server.py").read_text())
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        level = module.AuthLevel.NORMAL
        for decorator in node.decorator_list:
            if isinstance(decorator, ast.Call) and isinstance(decorator.func, ast.Name) and decorator.func.id == "auth_level":
                level = getattr(module.AuthLevel, decorator.args[0].attr)
        for decorator in node.decorator_list:
            if not isinstance(decorator, ast.Call) or not isinstance(decorator.func, ast.Attribute):
                continue
            if not decorator.args or not isinstance(decorator.args[0], ast.Constant):
                continue
            methods = [decorator.func.attr.upper()]
            if decorator.func.attr == "api_route":
                methods = next(ast.literal_eval(k.value) for k in decorator.keywords if k.arg == "methods")
            for method in methods:
                routes[method, decorator.args[0].value] = level
    paths = ["/generate", "/v1/completions", "/v1/chat/completions", "/flush_cache", "/abort_request",
             "/add_external_corpus", "/remove_external_corpus", "/list_external_corpora",
             "/v1/loads", "/get_load", "/server_info", "/get_server_info", "/model_info", "/get_model_info",
             "/v1/models", "/v1/models/org/model", "/tokenize", "/detokenize", "/v1/tokenize", "/v1/detokenize",
             "/health", "/health_generate", "/healthy-unknown", "/ready", "/ready_unknown", "/metrics", "/metrics-extra", "/unknown"]
    headers = [None, "", "Bearer user", "bearer user", "bEaReR user", "BEARER admin", "Bearer admin",
               "Bearer wrong", "Basic user", "Bearer", "Bearer  user", "Bearer user ", "Bearer\tuser", "Bearer user\0"]
    rows, expected = [], []
    for method, path, keys, header, level_name in itertools.product(
            ["GET", "POST", "PUT", "DELETE", "HEAD", "OPTIONS"], paths,
            [(None, None), ("user", None), (None, "admin"), ("user", "admin")], headers,
            [None, "normal", "admin_optional", "admin_force"]):
        row = dict(method=method, path=path, api_key=keys[0], admin_api_key=keys[1], authorization_header=header)
        if level_name is not None:
            row["level"] = level_name
        level = module.AuthLevel(level_name) if level_name else routes.get((method, path), module.AuthLevel.NORMAL)
        decision = module.decide_request_auth(**{k: v for k, v in row.items() if k != "level"}, auth_level=level)
        rows.append(row)
        expected.append(dict(allowed=decision.allowed, error_status_code=decision.error_status_code))
    result = subprocess.run([sys.argv[1]], input="".join(json.dumps(r) + "\n" for r in rows), text=True, capture_output=True, check=True)
    actual = [json.loads(line) for line in result.stdout.splitlines()]
    assert len(actual) == len(expected), (len(actual), len(expected))
    for row, want, got in zip(rows, expected, actual):
        assert got == want, (row, want, got)
    route_cases = 0
    if len(sys.argv) > 2:
        # Send the same matrix through the actual production socket dispatcher.
        selected = [(r, e) for r, e in zip(rows, expected) if "level" not in r]
        with tempfile.TemporaryDirectory(dir=os.environ["TMPDIR"], prefix="http-auth-") as fixture:
            subprocess.run([sys.argv[3], "--fixture", fixture], check=True)
            result = subprocess.run([sys.argv[2], fixture],
                input="".join(json.dumps(r) + "\n" for r, _ in selected),
                text=True, capture_output=True, check=True)
            replies = [json.loads(line) for line in result.stdout.splitlines()]
            assert len(replies) == len(selected)
            for (row, decision), reply in zip(selected, replies):
                if decision["allowed"]:
                    assert reply["status"] not in (401, 403), (row, reply)
                else:
                    assert reply["status"] == decision["error_status_code"], (row, reply)
                    assert json.loads(reply["body"]) == {"error": "Unauthorized" if reply["status"] == 401 else "Forbidden"}, (row, reply)
            # The aliases and model-path route run the same handlers.
            def call(path, body="{}"):
                row = dict(method="POST" if "tokenize" in path else "GET", path=path,
                           api_key=None, admin_api_key=None, authorization_header=None, body=body)
                result = subprocess.run([sys.argv[2], fixture], input=json.dumps(row) + "\n", text=True, capture_output=True, check=True)
                reply = json.loads(result.stdout)
                return reply["status"], json.loads(reply["body"])
            for path, body in [("tokenize", '{"prompt":"ab"}'), ("detokenize", '{"tokens":[0,1]}')]:
                assert call("/" + path, body) == call("/v1/" + path, body)
            assert call("/server_info") == call("/get_server_info")
            status, card = call("/v1/models/org%2Fmodel")
            assert status == 200 and card["id"] == card["root"] == "org/model", (status, card)
            status, error = call("/v1/models/missing")
            assert status == 404 and error == {"error": {"message": "The model 'missing' does not exist", "type": "invalid_request_error", "param": "model", "code": "model_not_found"}}, error
        route_cases = len(selected)
    print(json.dumps(dict(cases=len(rows), route_cases=route_cases, revision=revision, status="pass")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
