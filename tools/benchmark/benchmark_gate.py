#!/usr/bin/env python3
"""Run the fixed 10K/1K parity gate and write machine-readable evidence.

This is a development/CI tool.  The native serving process remains Python-free.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import statistics
import struct
import subprocess
import threading
import time
from typing import Any
import urllib.request


DEFAULT_PROMPT_TOKENS = 10_000
DEFAULT_GENERATED_TOKENS = 1_000
DEFAULT_TOKEN_ID = 9419


def token_hash(token_ids: list[int]) -> str:
    digest = hashlib.sha256()
    for token_id in token_ids:
        digest.update(struct.pack("<I", token_id))
    return digest.hexdigest()


class MemorySampler:
    def __init__(self, gpu_indexes: list[int], compute_processes: bool = False) -> None:
        self._gpu_indexes = gpu_indexes
        self.compute_processes = compute_processes
        self._gpu_uuids = {}
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.peak_mib = {str(index): 0 for index in gpu_indexes}

    @property
    def gpu_identity(self) -> dict[str, str]:
        return {index: uuid for uuid, index in self._gpu_uuids.items()}

    def __enter__(self) -> "MemorySampler":
        self._thread = threading.Thread(target=self._sample, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()

    def _process_memory(self) -> dict[str, int]:
        # Device totals include driver bookkeeping outside the rank processes.
        if not self._gpu_uuids:
            rows = subprocess.check_output([
                "nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader,nounits",
                "-i", ",".join(map(str, self._gpu_indexes))], text=True, timeout=10,
                env=dict(os.environ, GPU_LOCK_QUIET="1"))
            self._gpu_uuids = {uuid.strip(): index.strip()
                               for index, uuid in (row.split(",") for row in rows.splitlines())}
            if set(self._gpu_uuids.values()) != set(map(str, self._gpu_indexes)):
                raise ValueError('GPU inventory does not cover the requested physical ranks')
        rows = subprocess.check_output([
            "nvidia-smi", "--query-compute-apps=pid,gpu_uuid,used_gpu_memory",
            "--format=csv,noheader,nounits"], text=True, timeout=10,
            env=dict(os.environ, GPU_LOCK_QUIET="1"))
        memory = {str(index): 0 for index in self._gpu_indexes}
        for row in rows.splitlines():
            pid, uuid, used = (part.strip() for part in row.split(","))
            index = self._gpu_uuids.get(uuid)
            if index is None:
                continue
            memory[index] += int(used)
        return memory

    def _sample(self) -> None:
        indexes = ",".join(str(index) for index in self._gpu_indexes)
        while not self._stop.is_set():
            try:
                if self.compute_processes:
                    for index, used in self._process_memory().items():
                        self.peak_mib[index] = max(self.peak_mib[index], used)
                    self._stop.wait(1.0)
                    continue
                result = subprocess.run(
                    [
                        "nvidia-smi",
                        "--query-gpu=index,memory.used",
                        "--format=csv,noheader,nounits",
                        "-i",
                        indexes,
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                    timeout=2,
                )
                for line in result.stdout.splitlines():
                    index, used = (part.strip() for part in line.split(",", 1))
                    self.peak_mib[index] = max(self.peak_mib[index], int(used))
            except (OSError, ValueError, subprocess.SubprocessError):
                pass
            # NVML queries can contend with latency-sensitive CUDA driver work.
            # One-second sampling is sufficient for these multi-second gates
            # without materially perturbing prefill or decode timing.
            self._stop.wait(1.0)


def parse_native_output(stdout: str, args: argparse.Namespace) -> dict[str, Any]:
    fields: dict[str, str] = {}
    for line in stdout.splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            fields[key] = value
    prefill_runs = [
        float(value)
        for value in fields["prefill_tokens_per_second_runs"].split(",")
    ]
    decode_runs = [
        float(value)
        for value in fields["decode_tokens_per_second_runs"].split(",")
    ]
    queue_runs = [
        float(value) for value in fields["queue_seconds_runs"].split(",")
    ]
    ttft_runs = [
        float(value) for value in fields["ttft_seconds_runs"].split(",")
    ]
    itl_runs = [
        float(value)
        for value in fields["inter_token_latency_seconds_runs"].split(",")
    ]
    makespan_runs = [
        float(value) for value in fields["makespan_seconds_runs"].split(",")
    ]
    measured_runs = []
    for (
        prefill_rate,
        decode_rate,
        queue_seconds,
        ttft,
        inter_token_latency,
        makespan,
    ) in zip(
        prefill_runs,
        decode_runs,
        queue_runs,
        ttft_runs,
        itl_runs,
        makespan_runs,
        strict=True,
    ):
        decode_seconds = (args.generated_tokens - 1) / decode_rate
        measured_runs.append(
            {
                "queue_seconds": queue_seconds,
                "ttft_seconds": ttft,
                "prefill_tokens_per_second": prefill_rate,
                "decode_seconds": decode_seconds,
                "decode_tokens_per_second": decode_rate,
                "inter_token_latency_seconds": inter_token_latency,
                "makespan_seconds": makespan,
                "total_seconds": makespan,
            }
        )
    expected_hash = token_hash([args.token_id] * args.generated_tokens)
    radix_cached_tokens = int(fields.get("radix_cached_tokens", "0"))
    radix_snapshot_count = int(fields.get("radix_snapshot_count", "0"))
    concurrent_requests = int(fields.get("concurrent_requests", "0"))
    concurrent_prompt_tokens = int(fields.get("concurrent_prompt_tokens", "0"))
    concurrent_generated_tokens = int(
        fields.get("concurrent_generated_tokens", "0")
    )
    concurrent_batch_seconds = float(
        fields.get("concurrent_batch_seconds", "0")
    )
    concurrent_requests_per_second = float(
        fields.get("concurrent_requests_per_second", "0")
    )
    concurrent_output_tokens_per_second = float(
        fields.get("concurrent_output_tokens_per_second", "0")
    )
    concurrent_total_tokens_per_second = float(
        fields.get("concurrent_total_tokens_per_second", "0")
    )
    concurrent_median_queue_seconds = float(
        fields.get("concurrent_median_queue_seconds", "0")
    )
    concurrent_median_ttft_seconds = float(
        fields.get("concurrent_median_ttft_seconds", "0")
    )
    concurrent_p95_ttft_seconds = float(
        fields.get("concurrent_p95_ttft_seconds", "0")
    )
    concurrent_median_itl_seconds = float(
        fields.get("concurrent_median_itl_seconds", "0")
    )
    concurrent_p95_itl_seconds = float(
        fields.get("concurrent_p95_itl_seconds", "0")
    )
    serial_batch_seconds = float(fields.get("serial_batch_seconds", "0"))
    serial_output_tokens_per_second = float(
        fields.get("serial_output_tokens_per_second", "0")
    )
    serial_total_tokens_per_second = float(
        fields.get("serial_total_tokens_per_second", "0")
    )
    serial_vs_concurrent_throughput_ratio = float(
        fields.get("serial_vs_concurrent_throughput_ratio", "0")
    )
    batch_size_histogram = [
        int(value)
        for value in fields.get("batch_size_histogram", "").split(",")
        if value
    ]
    timed_decode_tokens = int(fields.get("timed_decode_tokens", "0"))
    decode_tokens_batch_ge_2 = int(
        fields.get("decode_tokens_batch_ge_2", "0")
    )
    concurrent_timed_decode_tokens = int(
        fields.get("concurrent_timed_decode_tokens", "0")
    )
    concurrent_decode_tokens_batch_ge_2 = int(
        fields.get("concurrent_decode_tokens_batch_ge_2", "0")
    )
    batched_decode_fraction = float(
        fields.get("batched_decode_fraction", "0")
    )
    cached_pages = (
        radix_cached_tokens // int(fields.get("kv_page_size", "1"))
        if radix_cached_tokens
        else 0
    )
    radix_enabled = fields.get("radix_cache_enabled") == "true"
    expected_radix_tokens = (args.prompt_tokens - 1) // 64 * 64
    expected_radix_checkpoints: list[int] = []
    if radix_enabled and args.prompt_tokens > 64:
        chunk = 8192
        for end in range(chunk, args.prompt_tokens, chunk):
            checkpoint = end // 64 * 64
            if checkpoint > end - chunk:
                expected_radix_checkpoints.append(checkpoint)
        final_checkpoint = (args.prompt_tokens - 1) // 64 * 64
        final_begin = (args.prompt_tokens - 1) // chunk * chunk
        if final_checkpoint > final_begin:
            expected_radix_checkpoints.append(final_checkpoint)
    expected_total_radix_tokens = sum(expected_radix_checkpoints)
    radix_correct = (
        fields.get("radix_prefix_cache") == "true"
        and (
            (
                radix_enabled
                and fields.get("radix_cache_hit") == "true"
                and int(fields.get("radix_prefix_tokens", "0"))
                == expected_radix_tokens
                and radix_cached_tokens == expected_total_radix_tokens
                and radix_snapshot_count == len(expected_radix_checkpoints)
            )
            or (
                not radix_enabled
                and fields.get("radix_cache_hit") == "false"
                and int(fields.get("radix_prefix_tokens", "0")) == 0
                and radix_cached_tokens == 0
                and radix_snapshot_count == 0
            )
        )
    )
    histogram_max_batch = max(
        (index for index, count in enumerate(batch_size_histogram) if count),
        default=0,
    )
    observed_concurrent_decode_fraction = (
        concurrent_decode_tokens_batch_ge_2 / concurrent_timed_decode_tokens
        if concurrent_timed_decode_tokens
        else 0.0
    )
    graph_value = os.environ.get("QVAC_GRID_CUDA_GRAPH", "")
    graph_enabled = graph_value not in ("", "0", "false", "FALSE", "off", "OFF")
    graph_used = fields.get("cuda_graph_used") == "true"
    graph_nodes = int(fields.get("cuda_graph_nodes", "0"))
    graph_captures = int(fields.get("cuda_graph_capture_count", "0"))
    graph_replays = int(fields.get("cuda_graph_replay_count", "0"))
    graph_correct = (
        fields.get("concurrent_batch_cuda_graph_used") == "false"
        and fields.get("cuda_graph_node_scope") == "per_rank"
        and (
            (
                graph_enabled
                and graph_used
                and graph_nodes > 0
                and graph_captures == 1
                and graph_replays >= args.generated_tokens - 1
            )
            or (
                not graph_enabled
                and not graph_used
                and graph_nodes == 0
                and graph_captures == 0
                and graph_replays == 0
            )
        )
    )
    correctness = (
        int(fields["prompt_tokens"]) == args.prompt_tokens
        and int(fields["generated_tokens"]) == args.generated_tokens
        and int(fields["output_token"]) == args.token_id
        and fields["output_tokens_all_equal"] == "true"
        and fields.get("output_tokens_consistent") == "true"
        and fields["python_runtime_mapped"] == "false"
        and fields.get("worker_processes") == "true"
        and fields.get("spawned_before_cuda") == "true"
        and fields.get("worker_python_runtime_mapped") == "false"
        and fields.get("request_pool") == "true"
        and fields.get("request_mapping_cleared") == "true"
        and int(fields.get("request_mapping_entries_after", "-1")) == 0
        and fields.get("request_slot_reused") == "true"
        and fields.get("request_pool_available_after")
        == fields.get("request_pool_capacity")
        and fields.get("paged_kv_pool") == "true"
        and fields.get("kv_page_size") == "64"
        and int(fields.get("kv_available_pages_after", "0")) + cached_pages
        == int(fields.get("kv_page_count", "0"))
        and fields.get("kv_page_table_cleared") == "true"
        and int(fields.get("kv_page_table_entries_after", "-1")) == 0
        and fields.get("mamba_state_pool") == "true"
        and fields.get("mamba_state_slot") == "1"
        and int(fields.get("mamba_state_available_after", "0"))
        + radix_snapshot_count
        == int(fields.get("mamba_state_capacity", "0"))
        and fields.get("mamba_state_cleared") == "true"
        and radix_correct
        and int(fields.get("radix_lock_count_after", "-1")) == 0
        and fields.get("radix_locks_cleared") == "true"
        and fields.get("authoritative_resource_observations") == "true"
        and fields.get("scheduler_zero_mq") == "true"
        and fields.get("scheduler_concurrency") == "true"
        and fields.get("ordered_streams") == "true"
        and fields.get("targeted_cancellation") == "true"
        and fields.get("duplicate_request_rejected") == "true"
        and fields.get("plan_consensus") == "true"
        and fields.get("result_consensus") == "true"
        and concurrent_requests >= 2
        and fields.get("concurrent_requests_completed") == "true"
        and concurrent_prompt_tokens == concurrent_requests * args.prompt_tokens
        and concurrent_generated_tokens
        == concurrent_requests * args.generated_tokens
        and concurrent_batch_seconds > 0.0
        and concurrent_requests_per_second > 0.0
        and concurrent_output_tokens_per_second > 0.0
        and concurrent_total_tokens_per_second > 0.0
        and concurrent_median_queue_seconds >= 0.0
        and concurrent_median_ttft_seconds > 0.0
        and concurrent_p95_ttft_seconds >= concurrent_median_ttft_seconds
        and concurrent_median_itl_seconds > 0.0
        and concurrent_p95_itl_seconds >= concurrent_median_itl_seconds
        and int(fields.get("max_batch_size", "0")) > 1
        and batch_size_histogram
        and histogram_max_batch == int(fields.get("max_batch_size", "0"))
        and timed_decode_tokens >= decode_tokens_batch_ge_2
        and concurrent_timed_decode_tokens > 0
        and concurrent_decode_tokens_batch_ge_2
        <= concurrent_timed_decode_tokens
        and abs(batched_decode_fraction - observed_concurrent_decode_fraction)
        < 1e-6
        and batched_decode_fraction >= 0.9
        and fields.get("decode_batch_fraction_accepted") == "true"
        and serial_batch_seconds > 0.0
        and serial_output_tokens_per_second > 0.0
        and serial_total_tokens_per_second > 0.0
        and serial_vs_concurrent_throughput_ratio > 0.0
        and graph_correct
    )
    return {
        "runs": {
            "prefill_tokens_per_second": prefill_runs,
            "decode_tokens_per_second": decode_runs,
            "requests": measured_runs,
        },
        "metrics": {
            "median_prefill_tokens_per_second": statistics.median(prefill_runs),
            "median_decode_tokens_per_second": statistics.median(decode_runs),
            "median_ttft_seconds": statistics.median(
                run["ttft_seconds"] for run in measured_runs
            ),
            "median_queue_seconds": statistics.median(
                run["queue_seconds"] for run in measured_runs
            ),
            "median_inter_token_latency_seconds": statistics.median(
                run["inter_token_latency_seconds"] for run in measured_runs
            ),
            "median_total_seconds": statistics.median(
                run["makespan_seconds"] for run in measured_runs
            ),
            "median_makespan_seconds": statistics.median(
                run["makespan_seconds"] for run in measured_runs
            ),
            "serial_batch_seconds": serial_batch_seconds,
            "serial_output_tokens_per_second": serial_output_tokens_per_second,
            "serial_total_tokens_per_second": serial_total_tokens_per_second,
            "serial_vs_concurrent_throughput_ratio": (
                serial_vs_concurrent_throughput_ratio
            ),
            "batch_size_histogram": batch_size_histogram,
            "timed_decode_tokens": timed_decode_tokens,
            "decode_tokens_batch_ge_2": decode_tokens_batch_ge_2,
            "concurrent_timed_decode_tokens": concurrent_timed_decode_tokens,
            "concurrent_decode_tokens_batch_ge_2": (
                concurrent_decode_tokens_batch_ge_2
            ),
            "batched_decode_fraction": batched_decode_fraction,
            "preemption_count": int(fields.get("preemption_count", "0")),
            "prefix_cache_hit_count": int(
                fields.get("prefix_cache_hit_count", "0")
            ),
            "concurrent": {
                "requests": concurrent_requests,
                "prompt_tokens": concurrent_prompt_tokens,
                "generated_tokens": concurrent_generated_tokens,
                "batch_seconds": concurrent_batch_seconds,
                "makespan_seconds": concurrent_batch_seconds,
                "requests_per_second": concurrent_requests_per_second,
                "output_tokens_per_second": concurrent_output_tokens_per_second,
                "total_tokens_per_second": concurrent_total_tokens_per_second,
                "median_queue_seconds": concurrent_median_queue_seconds,
                "median_ttft_seconds": concurrent_median_ttft_seconds,
                "p95_ttft_seconds": concurrent_p95_ttft_seconds,
                "median_inter_token_latency_seconds": (
                    concurrent_median_itl_seconds
                ),
                "p95_inter_token_latency_seconds": concurrent_p95_itl_seconds,
            },
        },
        "correctness": {
            "passed": correctness,
            "generated_token_sha256": expected_hash if correctness else None,
            "python_runtime_mapped": fields["python_runtime_mapped"] == "true",
            "worker_processes": fields.get("worker_processes") == "true",
            "spawned_before_cuda": fields.get("spawned_before_cuda") == "true",
            "worker_python_runtime_mapped": (
                fields.get("worker_python_runtime_mapped") == "true"
            ),
            "request_pool": fields.get("request_pool") == "true",
            "request_pool_capacity": int(fields.get("request_pool_capacity", "0")),
            "request_pool_available_after": int(
                fields.get("request_pool_available_after", "0")
            ),
            "request_mapping_cleared": (
                fields.get("request_mapping_cleared") == "true"
            ),
            "request_mapping_entries_after": int(
                fields.get("request_mapping_entries_after", "0")
            ),
            "request_slot_reused": fields.get("request_slot_reused") == "true",
            "paged_kv_pool": fields.get("paged_kv_pool") == "true",
            "kv_page_size": int(fields.get("kv_page_size", "0")),
            "kv_page_count": int(fields.get("kv_page_count", "0")),
            "kv_available_pages_after": int(
                fields.get("kv_available_pages_after", "0")
            ),
            "kv_page_table_cleared": (
                fields.get("kv_page_table_cleared") == "true"
            ),
            "kv_page_table_entries_after": int(
                fields.get("kv_page_table_entries_after", "0")
            ),
            "mamba_state_pool": fields.get("mamba_state_pool") == "true",
            "mamba_state_slot": int(fields.get("mamba_state_slot", "-1")),
            "mamba_state_capacity": int(
                fields.get("mamba_state_capacity", "0")
            ),
            "mamba_state_available_after": int(
                fields.get("mamba_state_available_after", "0")
            ),
            "mamba_state_cleared": (
                fields.get("mamba_state_cleared") == "true"
            ),
            "radix_prefix_cache": fields.get("radix_prefix_cache") == "true",
            "radix_cache_enabled": fields.get("radix_cache_enabled") == "true",
            "radix_cache_hit": fields.get("radix_cache_hit") == "true",
            "radix_prefix_tokens": int(fields.get("radix_prefix_tokens", "0")),
            "radix_cached_tokens": radix_cached_tokens,
            "radix_snapshot_count": radix_snapshot_count,
            "radix_splits": int(fields.get("radix_splits", "0")),
            "radix_evictions": int(fields.get("radix_evictions", "0")),
            "radix_lock_count_after": int(
                fields.get("radix_lock_count_after", "0")
            ),
            "radix_locks_cleared": (
                fields.get("radix_locks_cleared") == "true"
            ),
            "resource_high_watermarks": {
                "request_slots": int(
                    fields.get("request_slots_high_watermark", "0")
                ),
                "kv_pages": int(fields.get("kv_pages_high_watermark", "0")),
                "kv_tokens": int(fields.get("kv_tokens_high_watermark", "0")),
                "recurrent_slots": int(
                    fields.get("recurrent_slots_high_watermark", "0")
                ),
                "radix_locks": int(
                    fields.get("radix_locks_high_watermark", "0")
                ),
                "radix_snapshots": int(
                    fields.get("radix_snapshots_high_watermark", "0")
                ),
            },
            "authoritative_resource_observations": (
                fields.get("authoritative_resource_observations") == "true"
            ),
            "scheduler_zero_mq": fields.get("scheduler_zero_mq") == "true",
            "scheduler_concurrency": (
                fields.get("scheduler_concurrency") == "true"
            ),
            "ordered_streams": fields.get("ordered_streams") == "true",
            "targeted_cancellation": (
                fields.get("targeted_cancellation") == "true"
            ),
            "duplicate_request_rejected": (
                fields.get("duplicate_request_rejected") == "true"
            ),
            "plan_consensus": fields.get("plan_consensus") == "true",
            "result_consensus": fields.get("result_consensus") == "true",
            "concurrent_requests": concurrent_requests,
            "concurrent_requests_completed": (
                fields.get("concurrent_requests_completed") == "true"
            ),
            "max_batch_size": int(fields.get("max_batch_size", "0")),
            "worker_pids": [
                int(value)
                for value in fields.get("worker_pids", "").split(",")
                if value
            ],
            "cuda_graph_used": fields.get("cuda_graph_used") == "true",
        },
        "raw_stdout": stdout,
    }


def run_native(args: argparse.Namespace) -> dict[str, Any]:
    command = list(args.command)
    if command and command[0] == "--":
        command.pop(0)
    if not command:
        raise ValueError("native backend requires an executable command after --")
    environment = os.environ.copy()
    environment.update(
        {
            "CUDA_DISABLE_PTX_JIT": "1",
            "QVAC_GRID_BENCH_REPEATS": str(args.repeats),
            "QVAC_GRID_IGNORE_EOS": "1",
            "QVAC_GRID_PROFILE_WARMUP": "1",
        }
    )
    if args.radix_off_concurrency_gate:
        environment["QVAC_GRID_DISABLE_RADIX_CACHE"] = "1"
    result = subprocess.run(
        command,
        check=True,
        capture_output=True,
        text=True,
        env=environment,
    )
    parsed = parse_native_output(result.stdout, args)
    parsed["command"] = command
    # These variables select materially different AOT/fallback paths. Preserve
    # them in the raw report so a later stage cannot appear to regress simply
    # because its shell omitted an accepted-stage kernel module.
    recorded_environment = (
        "CUDA_VISIBLE_DEVICES",
        "CUDA_DISABLE_PTX_JIT",
        "QVAC_GRID_CUDA_GRAPH",
        "QVAC_GRID_DISABLE_RADIX_CACHE",
        "QVAC_GRID_MODEL_REGISTRY",
        "QVAC_GRID_KERNEL_MANIFEST",
        "QVAC_GRID_HYPERCONNECTION_OPS",
        "QVAC_GRID_FLASH_ATTN_OPS",
        "LD_LIBRARY_PATH",
    )
    parsed["environment"] = {
        name: environment[name]
        for name in recorded_environment
        if name in environment
    }
    return parsed


def post_json(url: str, payload: dict[str, Any], timeout: int = 3600):
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    return urllib.request.urlopen(request, timeout=timeout)


def flush_upstream(base_url: str) -> None:
    request = urllib.request.Request(base_url + "/flush_cache", data=b"")
    with urllib.request.urlopen(request, timeout=60) as response:
        body = response.read().decode()
    if "Cache flushed" not in body:
        raise RuntimeError("upstream cache flush was not acknowledged: " + body)


def run_upstream_request(args: argparse.Namespace) -> dict[str, Any]:
    payload = {
        "input_ids": [args.token_id] * args.prompt_tokens,
        "sampling_params": {
            "temperature": 0.0,
            "max_new_tokens": args.generated_tokens,
            "ignore_eos": True,
        },
        "stream": True,
    }
    start = time.perf_counter()
    first_token_time: float | None = None
    final: dict[str, Any] | None = None
    chunks = 0
    with post_json(args.url + "/generate", payload) as response:
        for raw_line in response:
            line = raw_line.decode().strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                continue
            final = json.loads(body)
            chunks += 1
            if first_token_time is None:
                first_token_time = time.perf_counter()
    end = time.perf_counter()
    if first_token_time is None or final is None:
        raise RuntimeError("upstream returned no streaming output")
    output_ids = final.get("output_ids", [])
    meta_info = final.get("meta_info", {})
    decode_seconds = end - first_token_time
    return {
        "ttft_seconds": first_token_time - start,
        "total_seconds": end - start,
        "decode_seconds": decode_seconds,
        "prefill_tokens_per_second": args.prompt_tokens / (first_token_time - start),
        "decode_tokens_per_second": (args.generated_tokens - 1) / decode_seconds,
        "stream_chunks": chunks,
        "cached_tokens": meta_info.get("cached_tokens"),
        "generated_tokens": len(output_ids),
        "generated_token_sha256": token_hash(output_ids),
        "passed": (
            len(output_ids) == args.generated_tokens
            and all(token_id == args.token_id for token_id in output_ids)
            and meta_info.get("cached_tokens") == 0
        ),
    }


def run_upstream(args: argparse.Namespace) -> dict[str, Any]:
    # Warm the model, graphs, clocks, and allocators, then remove its prefix.
    run_upstream_request(args)
    runs = []
    for _ in range(args.repeats):
        flush_upstream(args.url)
        runs.append(run_upstream_request(args))
    prefill = [run["prefill_tokens_per_second"] for run in runs]
    decode = [run["decode_tokens_per_second"] for run in runs]
    return {
        "url": args.url,
        "runs": runs,
        "metrics": {
            "median_prefill_tokens_per_second": statistics.median(prefill),
            "median_decode_tokens_per_second": statistics.median(decode),
            "median_ttft_seconds": statistics.median(
                run["ttft_seconds"] for run in runs
            ),
            "median_inter_token_latency_seconds": statistics.median(
                run["decode_seconds"] / (args.generated_tokens - 1)
                if args.generated_tokens > 1
                else 0.0
                for run in runs
            ),
            "median_total_seconds": statistics.median(
                run["total_seconds"] for run in runs
            ),
        },
        "correctness": {
            "passed": all(run["passed"] for run in runs),
            "generated_token_sha256": runs[-1]["generated_token_sha256"],
        },
    }


def apply_regression_gate(
    result: dict[str, Any],
    baseline_path: Path | None,
    minimum_ratio: float,
    radix_off_concurrency_gate: bool,
    minimum_concurrent_speedup: float,
) -> dict[str, Any]:
    gate = {"passed": result["correctness"]["passed"]}
    if baseline_path is not None:
        baseline = json.loads(baseline_path.read_text())
        current_metrics = result["metrics"]
        baseline_metrics = baseline["metrics"]
        prefill_ratio = (
            current_metrics["median_prefill_tokens_per_second"]
            / baseline_metrics["median_prefill_tokens_per_second"]
        )
        decode_ratio = (
            current_metrics["median_decode_tokens_per_second"]
            / baseline_metrics["median_decode_tokens_per_second"]
        )
        gate.update(
            {
                "minimum_ratio": minimum_ratio,
                "prefill_ratio": prefill_ratio,
                "decode_ratio": decode_ratio,
                "passed": gate["passed"]
                and prefill_ratio >= minimum_ratio
                and decode_ratio >= minimum_ratio,
            }
        )
    if radix_off_concurrency_gate:
        throughput_ratio = result["metrics"][
            "serial_vs_concurrent_throughput_ratio"
        ]
        radix_disabled = not result["correctness"]["radix_cache_enabled"]
        gate.update(
            {
                "radix_off_concurrency_gate": True,
                "minimum_concurrent_speedup": minimum_concurrent_speedup,
                "serial_vs_concurrent_throughput_ratio": throughput_ratio,
                "passed": gate["passed"]
                and radix_disabled
                and throughput_ratio >= minimum_concurrent_speedup,
            }
        )
    return gate


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("backend", choices=("native", "upstream"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline-json", type=Path)
    parser.add_argument("--minimum-ratio", type=float, default=0.95)
    parser.add_argument("--radix-off-concurrency-gate", action="store_true")
    parser.add_argument("--minimum-concurrent-speedup", type=float, default=1.5)
    parser.add_argument("--url", default="http://127.0.0.1:30000")
    parser.add_argument("--prompt-tokens", type=int, default=DEFAULT_PROMPT_TOKENS)
    parser.add_argument("--generated-tokens", type=int, default=DEFAULT_GENERATED_TOKENS)
    parser.add_argument("--token-id", type=int, default=DEFAULT_TOKEN_ID)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--http", action="store_true", help="Use the production HTTP server for either backend")
    parser.add_argument("--prompt-token-file", type=Path, help="Frozen token IDs from normal text (HTTP mode)")
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--prompt-stride", type=int, default=257)
    parser.add_argument("--gpu-indexes", default="0,1")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.repeats <= 0 or args.prompt_tokens <= 0 or args.generated_tokens <= 0:
        parser.error("token counts and repeats must be positive")
    if args.http and (args.prompt_token_file is None or args.concurrency <= 0 or args.generated_tokens < 2):
        parser.error("HTTP mode requires a prompt token file, positive concurrency and at least two output tokens")
    if args.minimum_concurrent_speedup <= 0:
        parser.error("--minimum-concurrent-speedup must be positive")
    if args.radix_off_concurrency_gate and args.backend != "native":
        parser.error("--radix-off-concurrency-gate requires the native backend")
    return args


def main() -> int:
    args = parse_args()
    gpu_indexes = [int(value) for value in args.gpu_indexes.split(",")]
    if args.http:
        # Exclude allocator state left by an earlier workload from this peak.
        # Each warmup/measured repetition also flushes inside the HTTP runner.
        flush_upstream(args.url)
    with MemorySampler(gpu_indexes) as memory:
        if args.http:
            import benchmark_gate_http
            backend_result = benchmark_gate_http.run(args, flush_upstream)
        else:
            backend_result = run_native(args) if args.backend == "native" else run_upstream(args)
    report: dict[str, Any] = {
        "schema_version": 1,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "host": os.environ.get("QVAC_GRID_BENCHMARK_HOST", socket.gethostname()),
        "backend": args.backend,
        "workload": {
            "prompt_tokens": args.prompt_tokens,
            "generated_tokens": args.generated_tokens,
            "token_id": args.token_id,
            "sampling": "greedy",
            "ignore_eos": True,
            "warmups": 1,
            "measured_repeats": args.repeats,
            "gpu_indexes": gpu_indexes,
        },
        **backend_result,
        "peak_gpu_memory_mib": memory.peak_mib,
    }
    if args.http:
        report["workload"].pop("token_id")
        report["workload"]["concurrency"] = args.concurrency
        report["workload"]["prompt_token_file_sha256"] = hashlib.sha256(args.prompt_token_file.read_bytes()).hexdigest()
        report["gate"] = benchmark_gate_http.compare(report, args.baseline_json)
    else:
        report["gate"] = apply_regression_gate(
            report,
            args.baseline_json,
            args.minimum_ratio,
            args.radix_off_concurrency_gate,
            args.minimum_concurrent_speedup,
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["gate"]["passed"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
