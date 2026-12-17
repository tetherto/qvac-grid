"""Read-only SGLang instrumentation. Set V41_TRACE_DIR and prepend this directory to PYTHONPATH."""
import os
if os.environ.get('V41_TRACE_DIR'):
    import json
    from pathlib import Path
    import torch
    from collections import defaultdict
    counts = defaultdict(int)
    names = {}
    installed = False
    forced_ids = json.loads(os.environ.get("V41_TRACE_FORCE_IDS", "[]"))
    sample_step = 0
    forward_step = -1
    max_calls = int(os.environ.get("V41_TRACE_MAX_CALLS", "0"))
    active_experts = None
    active_attention = None
    def dump(name, value):
        if not isinstance(value, torch.Tensor) or not value.is_cuda or value.device.index != 0:
            return
        root = Path(os.environ['V41_TRACE_DIR']) / 'rank0'
        root.mkdir(parents=True, exist_ok=True)
        n = forward_step; counts[name] += 1
        if max_calls and n >= max_calls: return
        host = value.detach().contiguous().cpu()
        filename = f'{name}.{n}.pt'
        torch.save(host, root / filename)
        with (root / 'index.jsonl').open('a') as f:
            f.write(json.dumps(dict(name=name, call=n, shape=list(host.shape), file=filename))+'\n')
    def install(model):
        global installed
        from sglang.srt.models import deepseek_v4_mhc as mhc
        for name, module in model.named_modules():
            names[id(module)] = name
            if hasattr(module, 'attn_hc'):
                names[id(module.attn_hc)] = name + '.attn'
                names[id(module.ffn_hc)] = name + '.ffn'
        if installed: return
        if os.environ.get('V41_TRACE_ATTENTION'):
            from sglang.kernels.ops.attention import flash_mla_interface
            import inspect
            def capture_flash(method, kind):
                original = getattr(flash_mla_interface.flash_mla, method)
                signature = inspect.signature(original)
                def captured(*args, **kwargs):
                    bound = signature.bind(*args, **kwargs)
                    bound.apply_defaults()
                    values = bound.arguments
                    observe = active_attention and (not max_calls or forward_step < max_calls)
                    if observe:
                        for key, value in values.items():
                            dump(active_attention + '.flash.' + key, value)
                    result = original(*args, **kwargs)
                    if observe:
                        dump(active_attention + '.flash.output', result[0])
                        q = values['q']
                        if q.device.index == 0:
                            scalar = dict(kind=kind, name=active_attention, call=forward_step,
                                          scale=values.get('sm_scale', values.get('softmax_scale')),
                                          dim=values.get('d_v', values.get('head_dim_v')))
                            root=Path(os.environ['V41_TRACE_DIR'])/'rank0'
                            with (root/'flash.jsonl').open('a') as f:
                                f.write(json.dumps(scalar)+'\n')
                    return result
                setattr(flash_mla_interface.flash_mla, method, captured)
            capture_flash('flash_mla_sparse_fwd', 'prefill')
            capture_flash('flash_mla_with_kvcache', 'decode')
        # These methods are called directly, bypassing nn.Module forward hooks.
        # Observe only: neither inputs nor outputs are replaced.
        def wrap(module, method, suffixes):
            original = getattr(module, method)
            def observed(*args, **kwargs):
                for i, value in enumerate(args):
                    dump(names[id(module)] + '.' + method + f'.input{i}', value)
                for key, value in kwargs.items():
                    dump(names[id(module)] + '.' + method + '.input_' + key, value)
                result = original(*args, **kwargs)
                values = result if isinstance(result, tuple) else (result,)
                for suffix, value in zip(suffixes, values):
                    dump(names[id(module)] + '.' + suffix, value)
                return result
            setattr(module, method, observed)
        repeat_moe = int(os.environ.get('V41_TRACE_MOE_REPEATS', '0'))
        if os.environ.get('V41_TRACE_MARLIN'):
            import importlib
            marlin = importlib.import_module('sglang.srt.layers.moe.fused_moe_triton.fused_marlin_moe')
            original_gemm = marlin.moe_wna16_marlin_gemm
            def gemm(*args, **kwargs):
                if active_experts and (not max_calls or forward_step < max_calls):
                    first = not kwargs['mul_topk_weights']
                    prefix = active_experts + '.marlin.'
                    dump(prefix + ('x' if first else 'activated'), args[0])
                    if forward_step == 0:
                        dump(prefix + ('w13' if first else 'w2'), args[2])
                        dump(prefix + ('s13' if first else 's2'), args[4])
                    if first:
                        for label, value in zip(('sorted', 'experts', 'count', 'weights'), args[10:14]):
                            dump(prefix + label, value)
                result = original_gemm(*args, **kwargs)
                if active_experts:
                    dump(active_experts + '.marlin.' + ('gate_up' if not kwargs['mul_topk_weights'] else 'down'), result)
                return result
            marlin.moe_wna16_marlin_gemm = gemm
            def capture_experts(module, name):
                original = module.forward
                def captured(*args, **kwargs):
                    global active_experts
                    active_experts = name
                    try:
                        return original(*args, **kwargs)
                    finally:
                        active_experts = None
                module.forward = captured
            for name, module in model.named_modules():
                if name.endswith('.mlp.experts'):
                    capture_experts(module, name)
        def repeat_experts(module, name):
            original = module.forward
            def repeated(*args, **kwargs):
                result = original(*args, **kwargs)
                # Preserve the first output even if a server buffer owner
                # reuses its storage during the diagnostic repetitions.
                first = result.clone()
                dump(name + '.repeat0', first)
                for repeat in range(1, repeat_moe):
                    other = original(*args, **kwargs)
                    dump(name + f'.repeat{repeat}', other)
                return first
            module.forward = repeated
        for name, module in model.named_modules():
            if repeat_moe and name.endswith('.mlp.experts'):
                repeat_experts(module, name)
            if type(module).__name__ == 'DeepseekV41Compressor':
                wrap(module, 'project', ('project_kv', 'project_score'))
                wrap(module, 'finish', ('latent',))
            if type(module).__name__ == 'DeepseekV41Indexer':
                for method in ('index_keys', 'queries', 'head_weights'):
                    wrap(module, method, (method,))
        for name, module in model.named_modules():
            if hasattr(module, 'freqs_cis'):
                dump(name+'.freqs_cis', torch.view_as_real(module.freqs_cis[:4096]).flatten(-2))
        installed = True
        old_stats = mhc._mix_stats_impl
        def stats(hc, x):
            result = old_stats(hc, x)
            name = names.get(id(hc), 'unknown')
            if name.endswith('.attn'): dump(name[:-5]+'.engram_out', x)
            for suffix, t in zip(('pre','post','combine'), result): dump(name+'.'+suffix, t)
            return result
        mhc._mix_stats_impl = stats
        old_combine = mhc.combine
        def combine(hc, state, *args, **kwargs):
            result = old_combine(hc, state, *args, **kwargs)
            dump(names.get(id(hc), 'unknown')+'.input', result)
            return result
        mhc.combine = combine
        old_post = mhc._post_fusion
        def post(hc, y, residual, coefficients, next):
            name = names.get(id(hc), 'unknown')
            dump(name+'.output', y)
            result = old_post(hc, y, residual, coefficients, next)
            dump(name+'.residual', result.residual)
            return result
        mhc._post_fusion = post
    def post(module, args, output):
        global sample_step
        if type(module).__name__ == 'Sampler' and forced_ids:
            if sample_step < len(forced_ids):
                output = torch.full_like(output, forced_ids[sample_step])
            sample_step += 1
            return output
        name = names.get(id(module))
        if type(module).__name__ == 'LogitsProcessor':
            dump('logits', getattr(output, 'next_token_logits', None))
        if not name: return
        if name == 'model.norm': dump(name, output)
        if '.self_attn.' in name or '.mlp.' in name or '.engram.' in name:
            dump(name, output[0] if isinstance(output, tuple) else output)
    def before(module, args):
        name = names.get(id(module), '')
        if args and name and ('.self_attn.' in name or '.mlp.' in name or '.engram.' in name):
            dump(name+'.input', args[0])
        if name.endswith('.engram') and len(args) >= 2:
            dump(name+'.hash_ids', args[1])
        if name.endswith('.engram.wkv') and args:
            dump(name[:-4]+'.gather', args[0])
    torch.nn.modules.module.register_module_forward_pre_hook(before)
    torch.nn.modules.module.register_module_forward_hook(post)

    # ModelRunner invokes .forward directly, so install the module hooks via a
    # wrapper loaded from this external tree; installed sources stay untouched.
    import sys, importlib.abc, importlib.machinery, functools
    class Loader(importlib.abc.Loader):
        def __init__(self, original): self.original = original
        def create_module(self, spec): return self.original.create_module(spec)
        def exec_module(self, module):
            self.original.exec_module(module)
            cls = module.DeepseekV4ForCausalLM
            original = cls.forward
            @functools.wraps(original)
            def forward(self, input_ids, *args, **kwargs):
                global forward_step
                forward_step += 1
                dump('input_ids', input_ids)
                install(self)
                return original(self, input_ids, *args, **kwargs)
            cls.forward = forward
            original_q = module.MQALayer._compute_q_b
            @functools.wraps(original_q)
            def query(self, *args, **kwargs):
                global active_attention
                active_attention = names.get(id(self))
                result = original_q(self, *args, **kwargs)
                dump(names.get(id(self), 'unknown')+'.q_rope', result)
                return result
            module.MQALayer._compute_q_b = query
    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            if fullname != 'sglang.srt.models.deepseek_v4': return None
            spec = importlib.machinery.PathFinder.find_spec(fullname, path)
            if spec is not None: spec.loader = Loader(spec.loader)
            return spec
    sys.meta_path.insert(0, Finder())
