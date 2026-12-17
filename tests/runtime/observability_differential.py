"""Compare native exposition and load shapes to immutable upstream git objects."""
import ast
import asyncio
import dataclasses
from collections import deque
from contextlib import contextmanager, nullcontext
import functools
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402

PIN = SGLANG_COMMIT


def definitions(root, relative, names, namespace):
    raw = subprocess.check_output(["git", "-C", root, "show", f"{PIN}:{relative}"])
    nodes = [node for node in ast.parse(raw).body
             if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in names
             or isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in names for t in node.targets)]
    module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
                             *nodes], type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), relative, "exec"), namespace)


def main():
    root = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
    if not root or not Path(root).is_dir():
        print("QVAC_GRID_TEST_SKIPPED: set QVAC_GRID_TEST_UPSTREAM_SOURCE"); return 0
    try:
        import msgspec
        from fastapi import HTTPException
        from fastapi.responses import ORJSONResponse
        from pydantic import BaseModel
        import prometheus_client as prom
        from prometheus_client.parser import text_string_to_metric_families
    except ImportError:
        print("QVAC_GRID_TEST_SKIPPED: msgspec, prometheus_client, fastapi and pydantic required"); return 0

    ns = dict(msgspec=msgspec)
    definitions(root, "python/sglang/srt/managers/load_snapshot.py",
                {"MemoryMetrics", "SpeculativeMetrics", "LoRAMetrics", "DisaggregationMetrics",
                 "QueueMetrics", "LoadSnapshot", "_CORE_KEYS", "_SECTION_FIELDS"}, ns)
    fixture = json.loads(subprocess.check_output([sys.argv[1], "--load"]))["loads"][0]
    kwargs = dict(fixture)
    kwargs["queues"] = ns["QueueMetrics"](**kwargs["queues"])
    kwargs["speculative"] = ns["SpeculativeMetrics"](**kwargs["speculative"])
    snapshot = ns["LoadSnapshot"](**kwargs)
    # Exercise the actual reference route and HTTP exception handler, rather
    # than comparing only LoadSnapshot.to_dict's inner ValueError.
    route_ns = dict(time=__import__("time"), datetime=__import__("datetime").datetime,
        timezone=__import__("datetime").timezone, HTTPException=HTTPException,
        router=SimpleNamespace(get=lambda *_: lambda fn: fn), Depends=lambda *_: None,
        _get_tokenizer_manager=lambda: None, __version__="reference",
        _accelerator_name=lambda: "Test device", _num_accelerators_per_dp_rank=lambda: 2)
    relative = "python/sglang/srt/entrypoints/v1_loads.py"
    raw = subprocess.check_output(["git", "-C", root, "show", f"{PIN}:{relative}"])
    route = next(n for n in ast.parse(raw).body if isinstance(n, ast.AsyncFunctionDef)
                 and n.name == "get_loads")
    exec(compile(ast.fix_missing_locations(ast.Module(body=[
        ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
        route], type_ignores=[])), relative, "exec"), route_ns)
    protocol = "python/sglang/srt/entrypoints/openai/protocol.py"
    schema_ns = dict(BaseModel=BaseModel)
    definitions(root, protocol, {"ErrorResponse"}, schema_ns)
    schema_ns["ErrorResponse"].model_rebuild(_types_namespace={"Optional": __import__("typing").Optional})
    relative = "python/sglang/srt/entrypoints/http_server.py"
    raw = subprocess.check_output(["git", "-C", root, "show", f"{PIN}:{relative}"])
    tree = ast.parse(raw)
    handler = next(n for n in tree.body if isinstance(n, ast.AsyncFunctionDef)
        and n.name == "validation_exception_handler"
        and any(isinstance(d, ast.Call) and d.args and isinstance(d.args[0], ast.Name)
                and d.args[0].id == "HTTPException" for d in n.decorator_list))
    handler.decorator_list = []
    # The handler first offers the error to the chat route's wire envelope.
    chat_error = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                      and n.name == "_chat_route_error_response")
    route_ns.update(ORJSONResponse=ORJSONResponse, ErrorResponse=schema_ns["ErrorResponse"])
    exec(compile(ast.fix_missing_locations(ast.Module(body=[
        ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
        chat_error, handler], type_ignores=[])), relative, "exec"), route_ns)

    class Manager:
        async def get_loads(self, include, dp_rank):
            snapshot.to_dict(set(include) if include else None)
            return [snapshot]

    includes = ["", "core", "queues", "spec", "queues,spec", "all", "memory",
                "core,queues", "bad", "core,bad", "unknown,queues", " , ", "zbad,abad"]
    for include in includes:
        actual = json.loads(subprocess.check_output([sys.argv[1], "--load", include]))
        try:
            expected = asyncio.run(route_ns["get_loads"](include=include, tokenizer_manager=Manager()))
            assert actual["loads"] == expected["loads"], (include, actual, expected)
        except HTTPException as error:
            response = asyncio.run(route_ns["validation_exception_handler"](
                SimpleNamespace(url=SimpleNamespace(path="/v1/loads"), scope={}), error))
            expected = json.loads(response.body)
            # Python's set repr order varies with its process hash seed;
            # C++ retains stable sorted order for the same invalid members.
            prefix, suffix = "Invalid include sections: ", ". Valid options: "
            if expected["message"].startswith(prefix):
                invalid, valid = expected["message"][len(prefix):].split(suffix, 1)
                expected["message"] = prefix + "{" + ", ".join(
                    repr(value) for value in sorted(ast.literal_eval(invalid))) + "}" + suffix + valid
            assert actual == expected, (include, actual, expected)

    ns = dict(get_observability=lambda: SimpleNamespace(prompt_tokens_buckets=None,
        generation_tokens_buckets=None), generate_buckets=lambda configured, defaults: defaults)
    definitions(root, "python/sglang/srt/observability/metrics_collector.py",
                {"_StatLoggerDIMixin", "TokenizerMetricsCollector"}, ns)
    registry = prom.CollectorRegistry()
    cls = ns["TokenizerMetricsCollector"]
    cls._counter_cls = functools.partial(prom.Counter, registry=registry)
    cls._gauge_cls = functools.partial(prom.Gauge, registry=registry)
    cls._histogram_cls = functools.partial(prom.Histogram, registry=registry)
    labels = dict(model_name='model"name\n', engine_type="unified", priority="")
    metrics = cls(labels=labels)
    request_labels = dict(labels, priority="-3")
    metrics.observe_time_to_first_token(request_labels, .2, stream=True)
    metrics.observe_inter_token_latency(request_labels, .12, 3)
    metrics.observe_inter_token_latency(request_labels, .9, 0)
    metrics.observe_inter_token_latency(request_labels, .9, -1)
    metrics.observe_one_finished_request(request_labels, 420, 4, 120, .32, True,
        spec_verify_ct=2, is_streaming=True, time_per_output_token=.04)
    metrics.observe_one_finished_request(request_labels, 700, 1, 0, 1.2, False)
    metrics.observe_one_aborted_request(labels)
    metrics.get_loads_duration_seconds.labels(**labels).observe(.001)

    def samples(text):
        result = {}
        for family in text_string_to_metric_families(text):
            for sample in family.samples:
                if sample.name.endswith("_created"):
                    continue
                labelset = dict(sample.labels)
                if "le" in labelset:
                    labelset["le"] = float(labelset["le"])
                result[(sample.name, tuple(sorted(labelset.items())))] = sample.value
        return result

    native = samples(subprocess.check_output([sys.argv[1], "--metrics"], text=True))
    expected = samples(prom.generate_latest(registry).decode())
    assert native.keys() == expected.keys(), (native.keys() - expected.keys(), expected.keys() - native.keys())
    for key in native:
        assert abs(native[key] - expected[key]) <= 1e-10, (key, native[key], expected[key])
    # Replay the reference queue helper, including shared known priorities and
    # clearing a queue: a disappeared priority must remain with value zero.
    relative = "python/sglang/srt/observability/metrics_collector.py"
    tree = ast.parse(subprocess.check_output(["git", "-C", root, "show", f"{PIN}:{relative}"]))
    collector = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "SchedulerMetricsCollector")
    # Take the queue histogram declaration and observation/retraction methods
    # directly from the reference collector. Replay duplicate and stale
    # snapshots and a scheduler restart on the native side; none may
    # lose/double work.
    init = next(n for n in collector.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")
    declarations = [n for n in init.body if isinstance(n, ast.Assign) and
        any(isinstance(t, ast.Attribute) and t.attr in {"queue_time", "num_retracted_reqs_total",
            "num_retracted_input_tokens_total", "num_retracted_output_tokens_total",
            "forward_execution_seconds_total"} for t in n.targets)]
    assert len(declarations) == 5
    registry = prom.CollectorRegistry()
    histogram_ns = dict(Histogram=functools.partial(prom.Histogram, registry=registry),
                        Counter=functools.partial(prom.Counter, registry=registry))
    obj = SimpleNamespace(labels=dict(model_name="model", engine_type="unified",
                          tp_rank="0", pp_rank="0", moe_ep_rank="0"))
    histogram_ns.update(self=obj, labels=obj.labels)
    exec(compile(ast.fix_missing_locations(ast.Module(body=declarations, type_ignores=[])), relative, "exec"), histogram_ns)
    methods = [n for n in collector.body if isinstance(n, ast.FunctionDef) and
               n.name in {"observe_queue_time", "_log_histogram", "increment_retracted_reqs",
                          "increment_forward_execution_seconds"}]
    exec(compile(ast.fix_missing_locations(ast.Module(body=[
        ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), *methods
    ], type_ignores=[])), relative, "exec"), histogram_ns)
    obj._log_histogram = functools.partial(histogram_ns["_log_histogram"], obj)
    for seconds in [0., .001, .00101, 3500., .5, 3000., .005]:
        histogram_ns["observe_queue_time"](obj, seconds)
    histogram_ns["increment_retracted_reqs"](obj, 2, 22, 8)
    for category, seconds in [("extend", .125), ("decode", .25), ("decode", .125)]:
        histogram_ns["increment_forward_execution_seconds"](obj, category, seconds)
    expected_histograms = samples(prom.generate_latest(registry).decode())
    queue_histograms = samples(subprocess.check_output([sys.argv[1], "--scheduler-queue-time"], text=True))
    queue_histograms = {key: value for key, value in queue_histograms.items() if key in expected_histograms}
    assert queue_histograms.keys() == expected_histograms.keys()
    for key, value in queue_histograms.items():
        assert math.isclose(value, expected_histograms[key], abs_tol=1e-10), (key, value, expected_histograms[key])

    # Run the reference timer itself with controllable asynchronous events. A
    # later complete event must wait behind an incomplete head, with no sync;
    # exceptions end intervals and nested wraps remain rejected.
    timer_ns = dict(deque=deque, contextmanager=contextmanager, nullcontext=nullcontext)
    definitions(root, "python/sglang/srt/utils/device_timer.py", {"DeviceTimer"}, timer_ns)
    states, reports, activity = [], [], []

    class Interval:
        def __init__(self):
            self.started = self.complete = self.ended = False
            self.seconds = (len(states) + 1) * .125
            states.append(self)
            self.observer = None

        def end(self, metadata):
            self.ended = True
            self.metadata = metadata

        def is_complete(self):
            return self.ended and self.complete

        def is_active(self):
            return not self.is_complete() and self.started

        def elapsed_time(self):
            return self.seconds * 1000

    timer_ns["_TimingInterval"] = SimpleNamespace(create=lambda **_: Interval())
    timer = timer_ns["DeviceTimer"](reporter=lambda category, t: reports.append([category, t]))
    with timer.wrap(dict(category="extend")):
        value = 17
    activity.append(timer.is_active())
    with timer.wrap(dict(category="decode")):
        states[1].complete = True
    assert not reports
    states[0].started = True
    activity.append(timer.is_active())
    states[0].complete = True
    timer._report(); timer._report()
    activity.append(timer.is_active())
    exception = nested = False
    try:
        with timer.wrap(dict(category="mixed")):
            raise RuntimeError("forward")
    except RuntimeError:
        exception = True
    states[2].complete = True
    timer._report()
    try:
        with timer.wrap(dict(category="idle")):
            states[3].complete = True
            with timer.wrap(dict(category="nested")):
                pass
    except AssertionError:
        nested = True
    expected_timer = dict(value=value, activity=activity, reports=reports,
                          exception=exception, nested=nested, created=len(states))
    native_timer = json.loads(subprocess.check_output([sys.argv[1], "--device-timer"], text=True))
    assert native_timer == expected_timer, (native_timer, expected_timer)
    # Take graph categories from the actual reference replay contexts. Execute
    # its context helper and asynchronous timer, including disabled forwards;
    # a speculative round reports separate phases without nested intervals.
    definitions(root, "python/sglang/srt/utils/device_timer.py", {"device_timer_ctx"}, timer_ns)
    categories = []
    for filename in ["eagle_draft_cuda_graph_runner.py", "eagle_draft_extend_cuda_graph_runner.py"]:
        raw = subprocess.check_output(["git", "-C", root, "show",
            f"{PIN}:python/sglang/srt/speculative/{filename}"])
        contexts = [n.args[1].value for n in ast.walk(ast.parse(raw))
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
            and n.func.id == "device_timer_ctx" and len(n.args) == 2
            and isinstance(n.args[1], ast.Constant)]
        assert len(contexts) == 1, contexts
        categories.extend(contexts)
    phases = [dict(category=c, enabled=enabled) for enabled in [False, True]
              for c in [categories[0], "target_verify", categories[1], "decode", "draft_extend_v2"]]
    states.clear(); reports.clear()
    callbacks = []
    timer = timer_ns["DeviceTimer"](reporter=lambda category, t: reports.append([category, t]))
    for phase in phases:
        with timer_ns["device_timer_ctx"](timer if phase["enabled"] else None, phase["category"]):
            callbacks.append(phase["category"])
            if phase["enabled"]: states[-1].complete = True
    timer._report()
    expected_spec_timer = dict(callbacks=callbacks, reports=reports, created=len(states))
    native_spec_timer = json.loads(subprocess.check_output([sys.argv[1], "--speculative-device-timer"],
        input=json.dumps(phases), text=True))
    assert native_spec_timer == expected_spec_timer, (native_spec_timer, expected_spec_timer)
    env_ns = dict(contextmanager=contextmanager)
    definitions(root, "python/sglang/srt/environ.py", {"EnvField", "EnvBool"}, env_ns)
    env_bool = env_ns["EnvBool"](False)
    env_cases = [None, "true", "TRUE", "1", "yes", "Y", "false", "0", "NO", "n", "", " true", "invalid"]
    for raw in env_cases:
        try:
            expected = env_bool.parse(raw) if raw is not None else False
        except ValueError:
            expected = False  # EnvField.get warns and resolves the default.
        actual = json.loads(subprocess.check_output([sys.argv[1], "--device-timer-env"] +
                            ([] if raw is None else [raw]), text=True))
        assert actual == expected, (raw, actual, expected)
    # Allocation constants run the reference declarations and emit_constants;
    # load rounding runs the actual MemoryMetrics constructor expression.
    memory_ns = dict(msgspec=msgspec)
    definitions(root, "python/sglang/srt/managers/load_snapshot.py", {"MemoryMetrics"}, memory_ns)
    graph_ns = {}
    definitions(root, "python/sglang/srt/model_executor/graph_memory_usage.py",
        {"GRAPH_MEMORY_USAGE_KEYS", "empty_graph_memory_usage", "merge_graph_memory_usage"}, graph_ns)
    relative_load = "python/sglang/srt/managers/scheduler_components/load_inquirer.py"
    load_tree = ast.parse(subprocess.check_output(["git", "-C", root, "show", f"{PIN}:{relative_load}"]))
    memory_call = next(n for n in ast.walk(load_tree) if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name) and n.func.id == "MemoryMetrics")
    memory_expression = compile(ast.fix_missing_locations(ast.Expression(memory_call)), relative_load, "eval")
    constant_names = {"max_total_num_tokens", "max_total_num_tokens_window", "max_total_num_tokens_swa",
        "weight_memory_usage_gb", "kv_cache_memory_usage_gb", "graph_memory_usage_gb",
        "max_running_requests_under_SLO", "page_size", "num_pages", "context_len",
        "startup_available_gpu_memory_gb"}
    constant_declarations = [n for n in init.body if isinstance(n, ast.Assign) and
        any(isinstance(t, ast.Attribute) and t.attr in constant_names for t in n.targets)]
    assert len(constant_declarations) == len(constant_names)
    # Window gauges are labelled by the __init__ local window_labelnames.
    window_labelnames = [n for n in init.body if isinstance(n, ast.Assign) and
        any(isinstance(t, ast.Name) and t.id == "window_labelnames" for t in n.targets)]
    assert len(window_labelnames) == 1
    constant_methods = [n for n in collector.body if isinstance(n, ast.FunctionDef)
                        and n.name in {"emit_constants", "_log_gauge", "_log_window_gauge"}]
    memory_events = [dict(weight=w, kv=k, available=5.4321, target=t, draft=d, swa=swa, window=window)
        for w, k in [(1.2345, 2.675), (1.2355, .0005), (.0001, .0009), (0., 0.)]
        for t, d, swa, window in [({}, {}, None, {}),
            ({"prefill": .12345, "decode": .25}, {}, None, {}),
            ({"target_verify": .5, "prefill": .125},
             {"draft_decode": .125, "draft_extend": .25, "draft_prefill": .01}, 512, {"window_128": 512}),
            ({"decode": -.0015, "extra_phase": .1}, {"decode": .25}, 0, {"window_4096": 0, "window": 64})]]
    native_memory = json.loads(subprocess.check_output([sys.argv[1], "--memory-usage"],
        input=json.dumps(memory_events), text=True))
    memory_samples = 0
    for event, result in zip(memory_events, native_memory, strict=True):
        registry = prom.CollectorRegistry()
        obj = SimpleNamespace(labels=dict(model_name="model", engine_type="unified",
                              tp_rank="0", pp_rank="0", moe_ep_rank="0"))
        constant_ns = dict(self=obj, labels=obj.labels,
            Gauge=functools.partial(prom.Gauge, registry=registry))
        exec(compile(ast.fix_missing_locations(ast.Module(
            body=window_labelnames + constant_declarations, type_ignores=[])), relative, "exec"), constant_ns)
        exec(compile(ast.fix_missing_locations(ast.Module(body=[
            ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
            *constant_methods], type_ignores=[])), relative, "exec"), constant_ns)
        obj._log_gauge = functools.partial(constant_ns["_log_gauge"], obj)
        obj._log_window_gauge = functools.partial(constant_ns["_log_window_gauge"], obj)
        merged = graph_ns["merge_graph_memory_usage"](event["target"], event["draft"])
        constant_ns["emit_constants"](obj, 1024, event["window"], event["swa"], event["weight"], event["kv"],
            merged, None, 16, 64, 4096, event["available"])
        expected = samples(prom.generate_latest(registry).decode())
        observed = {key: value for key, value in samples(result["metrics"]).items()
                    if key[0].removeprefix("sglang:") in constant_names}
        assert observed == expected, (event, observed, expected)
        memory_samples += len(expected)
        worker = SimpleNamespace(model_runner=SimpleNamespace(weight_load_mem_usage=event["weight"]),
                                 graph_memory_usage=event["target"])
        fake_scheduler = SimpleNamespace(tp_worker=worker, max_total_num_tokens=1024,
            token_to_kv_pool_allocator=SimpleNamespace(get_kvcache=lambda: SimpleNamespace(mem_usage=event["kv"])))
        expected_load = eval(memory_expression, dict(self=fake_scheduler, MemoryMetrics=memory_ns["MemoryMetrics"]))
        assert result["memory"] == msgspec.structs.asdict(expected_load), (event, result, expected_load)
    stats_ns = dict(dataclass=dataclasses.dataclass, field=dataclasses.field)
    definitions(root, relative, {"QueueCount", "SchedulerStats"}, stats_ns)
    log_stats = next(n for n in collector.body if isinstance(n, ast.FunctionDef) and n.name == "log_stats")
    stats_ns["time"] = __import__("time")
    exec(compile(ast.fix_missing_locations(ast.Module(body=[
        ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), log_stats
    ], type_ignores=[])), relative, "exec"), stats_ns)
    expected_stats = {}

    class GaugeReplay:
        enable_lora = enable_hierarchical_cache = enable_streaming_session = False
        routing_key_running_req_count = routing_key_all_req_count = SimpleNamespace(
            set_by_current_observations=lambda *_: None)
        labels = dict(model_name="model", engine_type="unified", tp_rank="0", pp_rank="0", moe_ep_rank="0")

        def __getattr__(self, name):
            return name

        def _log_gauge(self, name, value):
            expected_stats[("sglang:" + name, tuple(sorted(self.labels.items())))] = value

        def _log_window_gauge(self, name, data):
            for window, value in data.items():
                labels = dict(self.labels, window=window)
                expected_stats[("sglang:" + name, tuple(sorted(labels.items())))] = value

        def _log_gauge_queue_count(self, name, value):
            self._log_gauge(name, value.total)

    replay = GaugeReplay()
    common = dict(num_running_reqs=stats_ns["QueueCount"](2),
        num_queue_reqs=stats_ns["QueueCount"](3), num_grammar_queue_reqs=1,
        gen_throughput=12.5, cache_hit_rate=.25, num_used_tokens=32)
    for optional in [dict(decode_sum_seq_lens=42, new_token_ratio=.5, is_cuda_graph=1,
                          spec_accept_length=2.5, spec_accept_rate=.75),
                     dict(decode_sum_seq_lens=52, new_token_ratio=.25)]:
        stats_ns["log_stats"](replay, stats_ns["SchedulerStats"](**common, **optional))
    native_stats = samples(subprocess.check_output([sys.argv[1], "--scheduler-stats"], text=True))
    for key, value in expected_stats.items():
        assert key in native_stats, ("missing scheduler gauge", key)
        assert native_stats[key] == value or math.isnan(native_stats[key]) and math.isnan(value), (
            key, native_stats[key], value)
    method = next(n for n in collector.body if isinstance(n, ast.FunctionDef) and n.name == "_log_gauge_queue_count")
    queue_ns = {}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[
        ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), method
    ], type_ignores=[])), relative, "exec"), queue_ns)
    registry = prom.CollectorRegistry()
    obj = SimpleNamespace(labels=dict(model_name="model", engine_type="unified", priority="",
        tp_rank="0", pp_rank="0", moe_ep_rank="0"), _known_priorities=set())
    running = prom.Gauge("sglang:num_running_reqs", "running", obj.labels.keys(), registry=registry)
    waiting = prom.Gauge("sglang:num_queue_reqs", "waiting", obj.labels.keys(), registry=registry)
    for total, counts, gauge in [(2, {"-3": 2, "None": 1}, running), (3, {"8": 2}, waiting),
                                 (0, {}, running), (1, {"-3": 1}, waiting)]:
        queue_ns["_log_gauge_queue_count"](obj, gauge, SimpleNamespace(total=total, by_priority=counts))
    scheduler = samples(subprocess.check_output([sys.argv[1], "--scheduler-metrics"], text=True))
    queue_names = {"sglang:num_running_reqs", "sglang:num_queue_reqs"}
    actual = {key: value for key, value in scheduler.items() if key[0] in queue_names}
    expected_queues = samples(prom.generate_latest(registry).decode())
    assert actual == expected_queues, (actual, expected_queues)
    window_ns = dict(deque=deque, CACHE_HIT_RATE_WINDOW_SECONDS=15.)
    definitions(root, "python/sglang/srt/managers/scheduler_components/metrics_reporter.py",
                {"_CacheHitRateWindow"}, window_ns)
    window = window_ns["_CacheHitRateWindow"]()
    expected_window = [window.add(*args) for args in [(10, 20, 0.), (0, 20, 1.),
                       (0, 0, 15.), (0, 0, 16.), (30, 40, 20.)]]
    actual_window = json.loads(subprocess.check_output([sys.argv[1], "--cache-window"]))
    assert actual_window == expected_window, (actual_window, expected_window)

    methods = [n for n in collector.body if isinstance(n, ast.FunctionDef) and n.name in {
        "increment_realtime_tokens", "increment_effective_prefill_tokens",
        "increment_decode_cuda_graph_pass", "increment_prefill_cuda_graph_pass"}]
    exec(compile(ast.fix_missing_locations(ast.Module(body=[
        ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), *methods
    ], type_ignores=[])), relative, "exec"), queue_ns)
    registry = prom.CollectorRegistry()
    obj = SimpleNamespace(labels=dict(model_name="model", engine_type="unified",
        tp_rank="0", pp_rank="0", moe_ep_rank="0"))
    for name in ["realtime_tokens_total", "prefill_effective_tokens_total", "cuda_graph_passes_total"]:
        setattr(obj, name, prom.Counter("sglang:" + name, name,
            [*obj.labels, "mode"], registry=registry))
    for mode in ["input", "device_hit", "host_hit", "storage_hit"]:
        obj.prefill_effective_tokens_total.labels(**obj.labels, mode=mode)
    for compute, cache, effective, device in [(20, 10, 20, 10), (15, 5, 10, 0)]:
        queue_ns["increment_realtime_tokens"](obj, None, prefill_compute_tokens=compute, prefill_cache_tokens=cache)
        queue_ns["increment_effective_prefill_tokens"](obj, effective, device, 0, 0)
    queue_ns["increment_realtime_tokens"](obj, None, decode_tokens=15)
    queue_ns["increment_decode_cuda_graph_pass"](obj, True)
    queue_ns["increment_prefill_cuda_graph_pass"](obj, False)
    native_counters = samples(subprocess.check_output([sys.argv[1], "--scheduler-counters"], text=True))
    expected_counters = samples(prom.generate_latest(registry).decode())
    native_counters = {key: value for key, value in native_counters.items()
                       if key[0] in {sample[0] for sample in expected_counters}}
    assert native_counters == expected_counters, (native_counters, expected_counters)
    # Replay the reference's complete interval accounting method; injecting
    # the clocks exercises its delayed-event clamp without sleeping or a GPU.
    relative = "python/sglang/srt/managers/scheduler_components/metrics_reporter.py"
    timing_ns = dict(dataclass=dataclasses.dataclass, _SCHEDULER_TIME_ACCOUNTING_INTERVAL_NS=10**9)
    definitions(root, relative, {"_SchedulerTimeAccountingSnapshot"}, timing_ns)
    tree = ast.parse(subprocess.check_output(["git", "-C", root, "show", f"{PIN}:{relative}"]))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "SchedulerMetricsReporter")
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_record_scheduler_time")
    now = [0, 100]
    timing_ns.update(ENABLE_METRICS_DEVICE_TIMER=False,
        time=SimpleNamespace(monotonic_ns=lambda: now[0], process_time_ns=lambda: now[1]))
    exec(compile(ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])), relative, "exec"), timing_ns)
    expected_time = {}
    def increment(name, value):
        expected_time[name] = expected_time.get(name, 0.) + value
    obj = SimpleNamespace(enable_metrics=True,
        _scheduler_time_accounting=timing_ns["_SchedulerTimeAccountingSnapshot"].init(0, 100, True),
        metrics_collector=SimpleNamespace(
            increment_scheduler_idle_seconds=lambda t: increment("scheduler_idle_seconds_total", t),
            increment_scheduler_process_cpu_seconds=lambda t: increment("scheduler_process_cpu_seconds_total", t)),
        scheduler_stage_metrics=SimpleNamespace(drain=lambda _: {}))
    native_time = json.loads(subprocess.check_output([sys.argv[1], "--scheduler-time"]))
    events = [(False, 200000000, 200000000, 20000100),
              (True, 300000000, 300000000, 30000100),
              (False, 250000000, 500000000, 50000100),
              (True, 900000000, 1000000000, 100000100),
              (False, 1500000000, 1200000000, 120000100),
              (False, 2100000000, 2100000000, 210000100),
              (True, 2300000000, 2300000000, 230000100),
              (True, 3200000000, 3200000000, 320000100)]
    assert len(native_time) == len(events)
    for event, actual_time in zip(events, native_time):
        idle, event_ns, now[0], now[1] = event
        timing_ns["_record_scheduler_time"](obj, idle, event_ns)
        actual_time = {name: value for name, value in actual_time.items() if not isinstance(value, dict)}
        assert actual_time == expected_time, (event, actual_time, expected_time)
    time_metrics = samples(subprocess.check_output([sys.argv[1], "--scheduler-time-metrics"], text=True))
    time_metrics = {key: value for key, value in time_metrics.items()
                    if key[0] in {"sglang:" + name for name in expected_time}}
    expected_labels = tuple(sorted(dict(model_name="model", engine_type="unified",
                                      tp_rank="0", pp_rank="0", moe_ep_rank="0").items()))
    assert time_metrics == {("sglang:" + name, expected_labels): value
                            for name, value in expected_time.items()}, time_metrics

    # Execute Scheduler._record_step_counters itself, including completion
    # boundaries, launch cadence, pauses and health-check filtering.
    relative = "python/sglang/srt/managers/scheduler.py"
    tree = ast.parse(subprocess.check_output(["git", "-C", root, "show", f"{PIN}:{relative}"]))
    scheduler = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Scheduler")
    step_method = next(n for n in scheduler.body if isinstance(n, ast.FunctionDef)
                       and n.name == "_record_step_counters")
    now = [0.]
    step_ns = dict(STEP_MAX_US=2000000, time=SimpleNamespace(monotonic=lambda: now[0]),
                   is_health_check_generate_req=lambda req: req.health_check)
    definitions(root, relative, {"_accumulate_decode_moment"}, step_ns)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[
        ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
        step_method], type_ignores=[])), relative, "exec"), step_ns)
    # Pause windows are kept by the reference PauseState, on the same clock.
    pause_ns = dict(deque=deque, time=step_ns["time"])
    definitions(root, "python/sglang/srt/managers/scheduler_components/pause_state.py",
                {"PauseState", "PAUSE_WINDOWS_MAX"}, pause_ns)
    obj = SimpleNamespace(_prev_step=None, _prev_prefill_end_ts=None,
        pause_state=pause_ns["PauseState"](), total_prefill_busy_us=0,
        total_prefill_uncached_tokens=0, decode_moment_totals=[0.] * 6)
    def step(i, launch, end, prefill=False, tokens=0, size=2, generated=2, idle=False, health=False):
        return dict(action="step", forward_iter=i, launch_ts=launch, end_ts=end,
            is_prefill=prefill, extend_num_tokens=tokens, batch_size=size,
            generated=generated, after_idle_gap=idle, health_check=health)
    events = [step(1, 1., 1.25, True, 20, idle=True),
              step(2, 1.1, 1.5, True, 10),  # overlap: previous completion wins
              step(3, 1.625, 1.75), step(4, 1.875, 2.),
              step(5, 2., 2.125, generated=7),
              step(6, 5., 5.25),  # skip long decode cadence
              step(7, 5.125, 5.5, idle=True), step(8, 5.25, 5.5, size=0, generated=0),
              step(9, 5.375, 5.5, size=1, generated=3),
              step(10, 6., 9., True, 30),  # long prefill is real work
              step(11, 9., 9.25, True, 50, health=True),
              step(12, 9.125, 9.5, True, 12),
              dict(action="pause", now=9.625),
              step(13, 9.5, 9.875, True, 15),
              dict(action="resume", now=10.),
              step(14, 9.75, 10.25, True, 18),
              step(15, 10.5, 10.75), step(16, 10.625, 10.875, generated=9),
              step(17, 10.625, 11.),  # zero cadence
              step(18, 10.5, 11.125),  # negative cadence
              step(20, 11.25, 11.5),  # forward-iteration gap
              step(21, 11.5, 11.75), step(22, 12., 12.5, True, 24),
              step(23, 12.25, 12.375, True, 12)]  # non-positive completion span
    expected_steps = []
    for event in events:
        if event["action"] == "pause":
            now[0] = event["now"]
            obj.pause_state.pause()
            obj.pause_state.start_window()
        elif event["action"] == "resume":
            now[0] = event["now"]
            obj.pause_state.resume()
        else:
            prefill = event["is_prefill"]
            mode = SimpleNamespace(is_extend_without_speculative=lambda: prefill,
                is_decode=lambda: not prefill, is_target_verify=lambda: False,
                is_split_prefill=lambda: False)
            batch = SimpleNamespace(forward_mode=mode, forward_iter=event["forward_iter"],
                launch_ts=event["launch_ts"], after_idle_gap=event["after_idle_gap"],
                extend_num_tokens=event["extend_num_tokens"],
                reqs=[SimpleNamespace(health_check=event["health_check"])] * event["batch_size"])
            now[0] = event["end_ts"]
            step_ns["_record_step_counters"](obj, batch, SimpleNamespace(
                get_num_generated_tokens=lambda _: event["generated"]))
        expected_steps.append(dict(total_prefill_busy_us=obj.total_prefill_busy_us,
            total_prefill_uncached_tokens=obj.total_prefill_uncached_tokens,
            decode_moments=list(obj.decode_moment_totals) if obj.decode_moment_totals[0] else None))
    native_steps = json.loads(subprocess.check_output([sys.argv[1], "--step-counters"],
        input=json.dumps(events), text=True))
    assert native_steps == expected_steps, list(zip(events, native_steps, expected_steps))

    relative = "python/sglang/srt/managers/scheduler_components/metrics_reporter.py"
    tree = ast.parse(subprocess.check_output(["git", "-C", root, "show", f"{PIN}:{relative}"]))
    reporter = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "SchedulerMetricsReporter")
    methods = [n for n in reporter.body if isinstance(n, ast.FunctionDef)
               and n.name in {"update_device_timer", "_reset_device_timer_window"}]
    now = [0.]
    occupancy_ns = dict(ENABLE_METRICS_DEVICE_TIMER=True,
        time=SimpleNamespace(perf_counter=lambda: now[0], monotonic_ns=lambda: int(now[0] * 1e9)))
    exec(compile(ast.fix_missing_locations(ast.Module(body=methods, type_ignores=[])), relative, "exec"), occupancy_ns)
    window = SimpleNamespace(batch_count=0)
    def reset_window(_): window.batch_count = 0
    window.reset = reset_window
    obj = SimpleNamespace(forward_pass_device_timer=SimpleNamespace(_report=lambda: None),
        _device_timer_window_batch_count=0, _device_timer_window_gpu_time=0.,
        _device_timer_window_start=None, fwd_occupancy=float("nan"), decode_log_interval=3,
        _forward_occupancy_log_window=window, stats=SimpleNamespace(fwd_occupancy=float("nan")))
    occupancy_events = [dict(action="update", now=1.), dict(action="report", seconds=.125),
        dict(action="update", now=1.25), dict(action="report", seconds=.25),
        dict(action="update", now=1.5), dict(action="update", now=1.625),
        dict(action="report", seconds=.5), dict(action="update", now=1.75),
        dict(action="update", now=1.75), dict(action="idle"),
        dict(action="update", now=3.), dict(action="report", seconds=.125),
        dict(action="update", now=3.), dict(action="update", now=3.5)]
    expected_occupancy = []
    for event in occupancy_events:
        if event["action"] == "report": obj._device_timer_window_gpu_time += event["seconds"]
        elif event["action"] == "idle": occupancy_ns["_reset_device_timer_window"](obj)
        else:
            now[0] = event["now"]
            occupancy_ns["update_device_timer"](obj)
        expected_occupancy.append(obj.fwd_occupancy if math.isfinite(obj.fwd_occupancy) else None)
    native_occupancy = json.loads(subprocess.check_output([sys.argv[1], "--forward-occupancy"],
        input=json.dumps(occupancy_events), text=True))
    assert native_occupancy == expected_occupancy, (native_occupancy, expected_occupancy)
    print(json.dumps(dict(upstream=PIN, load_cases=len(includes), metric_samples=len(native),
                         queue_histogram_samples=len(queue_histograms),
                         memory_cases=len(memory_events), memory_constant_samples=memory_samples,
                         device_timer_intervals=expected_timer["created"],
                         speculative_timer_cases=len(phases),
                         device_timer_env_cases=len(env_cases),
                         step_counter_cases=len(events), occupancy_cases=len(occupancy_events),
                         scheduler_queue_samples=len(actual), cache_window_cases=len(actual_window),
                         scheduler_counter_samples=len(native_counters), scheduler_time_cases=len(native_time))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
