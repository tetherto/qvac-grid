"""CPU differential against SGLang's ServerArgs CLI, without resolution."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402

PIN = SGLANG_COMMIT

def reference_parser():
    source = os.environ.get('QVAC_GRID_TEST_UPSTREAM_SOURCE')
    if not source:
        print('QVAC_GRID_TEST_SKIPPED: set QVAC_GRID_TEST_UPSTREAM_SOURCE')
        return None, None
    source = Path(source)
    revision = subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD'], text=True).strip()
    if revision != PIN:
        raise RuntimeError(f'upstream must be pinned at {PIN}, got {revision}')
    # ServerArgs imports the reference runtime's dependencies. The build Python
    # need not have them; use the supplied reference environment when present.
    venv = os.environ.get('QVAC_GRID_TEST_UPSTREAM_VENV')
    if venv and Path(sys.prefix).resolve() != Path(venv).resolve():
        python = Path(venv) / 'bin' / 'python'
        if not python.is_file():
            print('QVAC_GRID_TEST_SKIPPED: upstream venv Python is missing')
            return None, None
        os.execv(str(python), [str(python), *sys.argv])
    sys.path.insert(0, str(source / 'python'))
    from sglang.srt.server_args import ServerArgs
    parser = argparse.ArgumentParser()
    ServerArgs.add_cli_args(parser)
    return parser, revision

def main():
    parser, revision = reference_parser()
    if parser is None:
        return 0
    fields = '''model_path host port tp_size ep_size pp_size dp_size context_length
      max_running_requests max_queued_requests max_total_tokens max_prefill_tokens chunked_prefill_size
      mem_fraction_static disable_cuda_graph disable_prefill_cuda_graph
      disable_custom_all_reduce enable_torch_symm_mem disable_radix_cache
      enable_priority_scheduling disable_priority_preemption schedule_low_priority_values_first
      schedule_conservativeness enable_mixed_chunk priority_scheduling_preemption_threshold
      sampling_defaults random_seed sampling_backend kv_cache_dtype page_size
      attention_backend prefill_attention_backend decode_attention_backend linear_attn_backend
      mamba_ssm_dtype mamba_full_memory_ratio mamba_track_interval max_mamba_cache_size
      mamba_radix_cache_strategy quantization bf16_gemm_backend served_model_name reasoning_parser tool_call_parser
      enable_deterministic_inference skip_server_warmup speculative_algorithm
      speculative_num_steps speculative_eagle_topk speculative_num_draft_tokens
      watchdog_timeout linear_attn_decode_backend linear_attn_verify_backend linear_attn_prefill_backend enforce_disable_flashinfer_allreduce_fusion
      enable_cache_report enable_metrics chat_template grammar_backend schedule_policy retraction_policy
      prefill_max_requests num_continuous_decode_steps default_priority_value
      disable_overlap_schedule enable_multimodal mm_attention_backend mm_process_config
      mm_processor_worker_num mm_io_worker_num allowed_media_domains media_url_max_file_size_mb
      mm_preprocess_cache_size_mb trust_mm_content_hashes limit_mm_data_per_request
      image_processor_backend disable_fast_image_processor mm_feature_transport
      trust_remote_code swa_full_tokens_ratio cuda_graph_max_bs_decode api_key admin_api_key
      disable_decode_cuda_graph disable_cuda_graph_padding cuda_graph_max_bs_prefill'''.split()
    optional_strings = set('''sampling_backend attention_backend prefill_attention_backend
      decode_attention_backend linear_attn_backend mamba_ssm_dtype quantization
      served_model_name reasoning_parser tool_call_parser speculative_algorithm
      linear_attn_prefill_backend linear_attn_decode_backend linear_attn_verify_backend chat_template grammar_backend
      mm_attention_backend mm_feature_transport api_key admin_api_key'''.split())
    cases = [[], ['--prefill-decode-interval', '0'], ['--prefill-decode-interval', '2'],
      ['--api-key', 'user'], ['--admin-api-key', 'admin'],
      ['--api-key', 'user', '--admin-api-key', 'admin'],
      ['--moe-runner-backend', 'marlin'], ['--enable-metrics'], ['--grammar-backend', 'xgrammar'], ['--linear-attn-decode-backend', 'flashinfer', '--linear-attn-verify-backend', 'triton'],
      ['--linear-attn-backend', 'triton', '--linear-attn-prefill-backend', 'flashinfer', '--linear-attn-verify-backend', 'flashinfer'], ['--cuda-graph-bs-decode', '1', '2', '4', '8'],
      ['--cuda-graph-bs-decode=1', '--cuda-graph-bs-decode', '2', '8'],
      ['--tp-size', '2', '--ep-size', '2'], ['--tp', '4'],
      ['--host=0.0.0.0', '--port=31007'], ['--port', '30001', '--port', '30002'],
      ['--context-length', '4096', '--max-total-tokens', '8192'],
      ['--mem-fraction-static', '0.923456789123', '--max-running-requests', '17'],
      ['--max-prefill-tokens', '8192', '--chunked-prefill-size', '-1'],
      ['--disable-cuda-graph', '--disable-prefill-cuda-graph'],
      ['--disable-decode-cuda-graph', '--disable-cuda-graph-padding', '--cuda-graph-max-bs-prefill', '512'],
      ['--disable-custom-all-reduce', '--enable-torch-symm-mem'],
      ['--disable-radix-cache', '--enable-mixed-chunk'],
      ['--enable-priority-scheduling', '--disable-priority-preemption'],
      ['--schedule-low-priority-values-first', '--schedule-conservativeness', '0.75'],
      ['--priority-scheduling-preemption-threshold', '-3'],
      ['--random-seed', '4294967295', '--sampling-backend', 'pytorch'],
      ['--sampling-defaults', 'openai', '--served-model-name', 'served name'],
      ['--attention-backend', 'flashinfer', '--mamba-full-memory-ratio', '0.9'],
      ['--max-mamba-cache-size', '73', '--mamba-track-interval', '64'],
      ['--max-queued-requests', '0'],
      ['--max-queued-requests', '2'],
      ['--enable-deterministic-inference', '--skip-server-warmup'],
      ['--watchdog-timeout', '123.5', '--enable-cache-report'],
      ['--linear-attn-prefill-backend', 'triton',
       '--enforce-disable-flashinfer-allreduce-fusion'],
      ['--chat-template', 'template with spaces.jinja'],
      ['--default-chat-template-kwargs', '{"enable_thinking":false,"nested":{"arbitrary":[1,"世界"]}}'],
      ['--speculative-algorithm', 'NEXTN', '--speculative-num-steps', '3',
       '--speculative-eagle-topk', '1', '--speculative-num-draft-tokens', '4']]
    cases.extend([['--schedule-policy', policy] for policy in
                  ['lpm', 'random', 'fcfs', 'dfs-weight', 'lof', 'priority', 'routing-key', 'hrrn']])
    cases.extend([['--bf16-gemm-backend', backend] for backend in ('auto', 'torch', 'cutedsl')])
    cases.append(['--bf16-gemm-backend', 'cutedsl', '--bf16-gemm-backend', 'torch'])
    cases.extend([['--retraction-policy', 'priority', '--prefill-max-requests', '5',
                   '--default-priority-value', '-4', '--num-continuous-decode-steps', '3'], ['--default-priority-value', '0']])
    cases.append(['--disable-overlap-schedule'])
    cases.extend([['--enable-multimodal'], ['--mm-feature-transport','cpu'],
      ['--mm-process-config','{"image":{"size":{"longest_edge":65536},"x":1.0}}'],
      ['--mm-preprocess-cache-size-mb','0'], ['--mm-preprocess-cache-size-mb','128','--trust-mm-content-hashes'],
      ['--mm-processor-worker-num','2','--mm-io-worker-num','16'],
      ['--allowed-media-domains','example.com','other.example','--media-url-max-file-size-mb','0'],
      ['--limit-mm-data-per-request','{"image":3}'],['--image-processor-backend','torchvision'],
      ['--disable-fast-image-processor'],['--mm-attention-backend','fa3']])
    # Exercise the complete served-model configuration together: checking flags
    # only in isolation can miss overwrites in the scheduler projection.
    served = ['--tp-size', '2', '--ep-size', '2', '--max-total-tokens', '49152',
              '--context-length', '32768', '--max-running-requests', '8',
              '--max-mamba-cache-size', '48', '--mem-fraction-static', '0.92',
              '--chunked-prefill-size', '8192', '--random-seed', '1234',
              '--cuda-graph-bs-decode', '1', '2', '4', '8']
    cases.extend([served, [*served, '--enable-deterministic-inference'],
                  [*served, '--max-queued-requests', '2', '--schedule-policy', 'lpm',
                   '--disable-overlap-schedule', '--prefill-max-requests', '3',
                   '--enable-priority-scheduling', '--default-priority-value', '-4']])
    cases.append([*served, '--enable-metrics', '--max-queued-requests', '0',
                  '--grammar-backend', 'xgrammar'])
    cases.extend([['--trust-remote-code'], ['--swa-full-tokens-ratio', '0.1'],
                  ['--cuda-graph-max-bs-decode', '8']])
    count = 0
    for flags in cases:
        expected = vars(parser.parse_args(['--model-path', 'dummy', *flags]))
        actual = json.loads(subprocess.check_output([sys.argv[1], '--model-path', 'dummy',
            '--artifacts', 'dummy', *flags], text=True))
        kwargs = actual['default_chat_template_kwargs']
        assert (json.loads(kwargs) if kwargs else None) == expected['default_chat_template_kwargs']
        if '--moe-runner-backend' in flags:
            assert actual['moe_runner_backend'] == expected['moe_runner_backend']
        for key in fields:
            want = expected[key]
            if want is None and key not in {'random_seed', 'max_queued_requests', 'prefill_max_requests', 'default_priority_value',
                'enable_multimodal','mm_process_config','mm_preprocess_cache_size_mb','limit_mm_data_per_request',
                'swa_full_tokens_ratio'}:
                want = '' if key in optional_strings else 0
            if actual[key] != want:
                raise AssertionError((flags, key, actual[key], want))
            count += 1
        assert actual['cuda_graph_batch_sizes'] == ','.join(
            str(n) for n in expected['cuda_graph_bs_decode'] or [])
        # Default and explicit intervals match the reference, including zero.
        interval = expected['prefill_decode_interval']
        assert actual['prefill_decode_interval'] == (0 if interval is None else interval)
        assert actual['maximum_http_requests'] == 0
    for removed in ['--cuda-graph', '--decode-graph-max-bs', '--prefill-graph-buckets']:
        result = subprocess.run([sys.argv[1], '--model', 'dummy', '--artifacts', 'dummy', removed],
                                text=True, capture_output=True)
        assert result.returncode == 2 and removed in result.stderr, result
    for backend in ('outlines', 'llguidance', 'none', 'missing-backend'):
        result = subprocess.run([sys.argv[1], '--model', 'dummy', '--artifacts', 'dummy',
                                 '--grammar-backend', backend], text=True, capture_output=True)
        assert result.returncode == 2 and backend in result.stderr, result
    for backend in ('gemv', 'missing-backend'):
        result = subprocess.run([sys.argv[1], '--model', 'dummy', '--artifacts', 'dummy',
                                 '--bf16-gemm-backend', backend], text=True, capture_output=True)
        assert result.returncode == 2 and '--bf16-gemm-backend' in result.stderr, result
    print(json.dumps({'status': 'pass', 'cases': len(cases), 'field_comparisons': count,
                      'removed_flags_rejected': 3, 'upstream': revision}))
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
