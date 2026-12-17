#!/usr/bin/env python3
"""Compare tool constraints with SGLang's schema builders, unmodified."""
from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import subprocess
import sys
import typing
import types
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402

PIN = SGLANG_COMMIT


def main():
    root = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
    if not root or not Path(root).is_dir():
        print("QVAC_GRID_TEST_SKIPPED: set QVAC_GRID_TEST_UPSTREAM_SOURCE")
        return
    try:
        import pydantic
    except ImportError:
        print("QVAC_GRID_TEST_SKIPPED: pydantic v2 required")
        return
    if subprocess.check_output(["git", "-C", root, "rev-parse", "HEAD"], text=True).strip() != PIN:
        raise RuntimeError("wrong upstream revision")
    ns = dict(vars(typing), BaseModel=pydantic.BaseModel, Field=pydantic.Field,
              model_serializer=pydantic.model_serializer, model_validator=pydantic.model_validator)

    module = types.ModuleType("upstream_json_tools_cpu")
    module.__dict__.update(ns)
    ns = module.__dict__
    sys.modules[module.__name__] = module

    def load(relative, names):
        path = Path(root) / "python/sglang/srt" / relative
        pinned = subprocess.check_output(["git", "-C", root, "show", f"{PIN}:{path.relative_to(root)}"])
        if path.read_bytes() != pinned:
            raise RuntimeError(f"modified upstream source: {path}")
        tree = ast.parse(path.read_text())
        definitions = {node.name: node for node in tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef))}
        selected = set(names)
        while True:
            found = {n.id for name in selected for n in ast.walk(definitions[name])
                     if isinstance(n, ast.Name) and n.id in definitions}
            if found <= selected: break
            selected |= found
        module = ast.Module(body=[node for node in tree.body if getattr(node, "name", None) in selected], type_ignores=[])
        exec(compile(module, str(path), "exec"), ns)

    load("entrypoints/openai/protocol.py", ["Tool", "ToolChoice"])
    load("function_call/utils.py", ["get_json_schema_constraint"])
    schemas = [None, {}, {"type":"object"},
        {"type":"object", "properties":{"z":{"type":"number"},"city":{"type":"string"}},"required":["city"]},
        {"type":"object", "properties":{"city":{"$ref":"#/$defs/City"}},"$defs":{"City":{"type":"string"}}},
        {"type":"object", "properties":{"city":{"type":"string","enum":["Montréal","東京"]}}}]
    cases = []
    for parameters in schemas:
        for choice in ("required", "named"):
            for parallel in (False, True):
                for count in (1, 2):
                    tools=[{"type":"function", "function":{"name":name,"parameters":parameters}}
                           for name in ("weather", "forecast")[:count]]
                    cases.append(dict(tools=tools,choice=choice,named="weather",parallel=parallel))
    for conflict in (False, True):
        tools=[{"type":"function","function":{"name":name,"parameters":{"$defs":{"City":{"type":kind}}}}}
               for name,kind in [("weather","string"),("forecast","integer" if conflict else "string")]]
        cases.append(dict(tools=tools,choice="required",named="",parallel=True))
    actual = [json.loads(line) for line in subprocess.check_output([sys.argv[1], "--replay"],
        input="".join(json.dumps(c,ensure_ascii=False)+"\n" for c in cases),text=True).splitlines()]
    records = []
    for i,(case,got) in enumerate(zip(cases,actual,strict=True)):
        tools = [ns["Tool"](**t) for t in case["tools"]]
        choice = "required" if case["choice"] == "required" else ns["ToolChoice"](type="function", function={"name":case["named"]})
        try: expected = {"schema":json.dumps(ns["get_json_schema_constraint"](tools, choice, case["parallel"]), ensure_ascii=False)}
        except ValueError as e: expected = {"error":str(e)}
        records.append(dict(case=case,native=got,upstream=expected))
        if got != expected:
            print(json.dumps(dict(index=i,**records[-1]),ensure_ascii=False,indent=2))
            raise AssertionError(f"case {i} differs")
    if len(sys.argv)>2: Path(sys.argv[2]).write_text(json.dumps(records,ensure_ascii=False,indent=2)+"\n")
    print(f"{len(cases)}/{len(cases)} JSON tool constraints match upstream {PIN}")

if __name__ == "__main__": main()
