"""Site hook for SGLang tensor-dump runs (serve_upstream.sh --tensor-dump).

The TensorDumper calls LogitsProcessorOutput.next_token_logits.cpu() on
every logits output, but the FlashInfer autotune warmup forward returns logits
of None, so the scheduler dies before serving. This hook patches add_tensor in
every process (scheduler workers included) to skip a None logits output.
Numerics and the autotuned tactics are untouched; the installed source tree
is not modified.
"""

import importlib.abc
import importlib.util
import sys

_TARGET = "sglang.srt.debug_utils.tensor_dump_forward_hook"


def _patch(module) -> None:
    dumper = module.TensorDumper
    original = dumper.add_tensor
    logits_type = module.LogitsProcessorOutput

    def add_tensor(self, name, tensor_item):
        if isinstance(tensor_item, logits_type) and tensor_item.next_token_logits is None:
            return
        return original(self, name, tensor_item)

    dumper.add_tensor = add_tensor

    # Some models invoke child.forward() directly, bypassing Module hooks.
    # Wrap forwards for diagnostics so those calls are recorded too, and flush
    # at the causal LM boundary after logits have been produced.
    def register(model, dump_dir, dump_layers, tp_size, tp_rank, pp_rank):
        recorder = dumper(dump_dir, dump_layers, tp_size, tp_rank, pp_rank)

        def snapshot(value):
            if isinstance(value, module.torch.Tensor):
                return value.detach().cpu().clone()
            if isinstance(value, logits_type):
                return snapshot(value.next_token_logits)
            if isinstance(value, (tuple, list)):
                return [snapshot(item) for item in value]
            return None

        def wrap(name, forward):
            def recorded(*args, **kwargs):
                # Fused mHC boundaries bypass the norm modules. Capture the
                # consumer input to compare the actual normalized activation.
                if name.endswith((".mlp", ".wo_b")):
                    value = kwargs.get("hidden_states")
                    if value is None and args:
                        value = args[0]
                    value = snapshot(value)
                    if value is not None:
                        recorder._current_tensors[name + ".input"] = value
                output = forward(*args, **kwargs)
                value = snapshot(output)
                if value is not None:
                    recorder._current_tensors[name or "logits"] = value
                if not name:
                    recorder.dump_current_tensors()
                return output

            return recorded

        # Record the completed collective and the actual mHC operands, rather
        # than comparing a deferred MoEOutput tuple with a reduced tensor.
        if type(model).__name__.startswith("DeepseekV4"):
            from sglang.srt.models import deepseek_v4_mhc as mhc
            from sglang.srt.models import deepseek_v4_boundary as boundary
            from sglang.srt.layers.attention.deepseek_v4_backend import DeepseekV4AttnBackend

            attention_forward = DeepseekV4AttnBackend.forward

            def recorded_attention(backend, q, k, v, layer, forward_batch, *args, **kwargs):
                name = f"model.layers.{layer.layer_id}.self_attn."
                recorder._current_tensors[name + "query"] = snapshot(q)
                output = attention_forward(backend, q, k, v, layer, forward_batch, *args, **kwargs)
                recorder._current_tensors[name + "attention_output"] = snapshot(output)
                return output

            DeepseekV4AttnBackend.forward = recorded_attention

            from sglang.srt.models import deepseek_v4 as dsv4

            wo_a_names = {
                child.weight.data_ptr(): name.removesuffix("wo_a")
                for name, child in model.named_modules()
                if name.endswith(".wo_a") and hasattr(child, "weight")
            }
            wo_a_matmul = dsv4._apply_wo_a_bf16_matmul
            rope_forward = dsv4.fused_rope_inplace
            rope_inputs = {}

            def recorded_rope(q, k, freqs, positions, inverse=False):
                if inverse:
                    rope_inputs["rope_frequencies"] = snapshot(
                        module.torch.view_as_real(freqs).flatten(-2).index_select(
                            0, positions.long()
                        )
                    )
                    rope_inputs["rope_positions"] = snapshot(positions)
                return rope_forward(q, k, freqs, positions, inverse=inverse)

            dsv4.fused_rope_inplace = recorded_rope

            def recorded_wo_a(output, weight, *args, **kwargs):
                name = wo_a_names.get(weight.data_ptr())
                if name is not None:
                    for key, value in rope_inputs.items():
                        recorder._current_tensors[name + key] = value
                    recorder._current_tensors[name + "inverse_rope"] = snapshot(output)
                    recorder._current_tensors[name + "wo_a.weight"] = snapshot(weight)
                return wo_a_matmul(output, weight, *args, **kwargs)

            dsv4._apply_wo_a_bf16_matmul = recorded_wo_a

            layer_names = {id(child): name for name, child in model.named_modules()}
            update_and_read = boundary.HcReadCall.update_and_read

            def recorded_boundary(read, update, value, residual, norm, **kwargs):
                name = layer_names[id(read.layer)] + (
                    ".hc_attn" if read.attention else ".hc_ffn"
                )
                # The ordinary (non-lagged) CUDA path bypasses _post_fusion,
                # including when it fuses the preceding post with this read.
                for suffix, operand in (("branch", value),
                                        ("residual", residual.streams),
                                        ("post", residual.post),
                                        ("comb", residual.comb)):
                    recorder._current_tensors[name + ".boundary_" + suffix] = snapshot(operand)
                result = update_and_read(read, update, value, residual, norm, **kwargs)
                rows, state = result
                for suffix, operand in (("input", rows), ("updated", state.streams),
                                        ("next_post", state.post),
                                        ("next_comb", state.comb)):
                    recorder._current_tensors[name + ".boundary_" + suffix] = snapshot(operand)
                # Replay the standalone read on the exact updated streams to
                # isolate fused-boundary accumulation from post arithmetic.
                # Diagnostic outputs only; the serving result stays untouched.
                if name == "model.layers.1.hc_attn" and not read.layer.boundary_pre_from_prev:
                    standalone, standalone_state = read.read(state.streams, norm)
                    for suffix, operand in (("input", standalone),
                                            ("post", standalone_state.post),
                                            ("comb", standalone_state.comb)):
                        recorder._current_tensors[name + ".standalone_" + suffix] = snapshot(operand)
                return result

            boundary.HcReadCall.update_and_read = recorded_boundary

            hc_names = {
                parameter.data_ptr(): name.removesuffix("_fn")
                for name, parameter in model.named_parameters()
                if name.endswith(("hc_attn_fn", "hc_ffn_fn"))
            }
            post_fusion = mhc._post_fusion

            def recorded_post(hc, out, residual, coefficients, next):
                name = hc_names.get(hc.fn.data_ptr())
                if name is not None:
                    for suffix, value in (("branch", out), ("residual", residual),
                                          ("coefficients", coefficients)):
                        recorder._current_tensors[name + "." + suffix] = snapshot(value)
                result = post_fusion(hc, out, residual, coefficients, next)
                if name is not None:
                    recorder._current_tensors[name + ".updated"] = snapshot(result.streams)
                return result

            mhc._post_fusion = recorded_post

        for name, child in model.named_modules():
            parts = name.split(".")
            if dump_layers is not None and "layers" in parts:
                index = parts.index("layers") + 1
                if index < len(parts) and parts[index].isdigit():
                    if int(parts[index]) not in dump_layers:
                        continue
            child.forward = wrap(name, child.forward)
        return recorder

    module.register_forward_hook_for_model = register


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname != _TARGET:
            return None
        sys.meta_path.remove(self)
        try:
            spec = importlib.util.find_spec(fullname)
        finally:
            sys.meta_path.insert(0, self)
        if spec is None or spec.loader is None:
            return spec
        loader = spec.loader
        original_exec = loader.exec_module

        def exec_module(module):
            original_exec(module)
            _patch(module)

        loader.exec_module = exec_module
        return spec


sys.meta_path.insert(0, _Finder())
