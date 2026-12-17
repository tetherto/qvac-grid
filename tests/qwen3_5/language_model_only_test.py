"""qwen3_5.py is_mrope_enabled: language_model_only gates multimodal positions.

Also the NEXTN draft layers the KV token budget prices: the MTP layers the
draft pool holds. Upstream (spec_aux_hidden_state.py) prices the target
config's num_nextn_predict_layers without a draft path (none for a Qwen3.5
config) and leaves the draft pool to the memory --mem-fraction-static keeps
free.
"""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

with tempfile.TemporaryDirectory(prefix="qvac-grid-q35-rope-") as directory:
    model = Path(directory)
    for nested in (False, True):
        for language_only in (None, False, True):
            for rope_key in ("rope_parameters", "rope_scaling"):
                for mrope in (None, [], [11, 11, 10]):
                    rope = {"rope_type": "default"}
                    if mrope is not None:
                        rope.update(mrope_section=mrope, mrope_interleaved=True)
                    text = {"full_attention_interval": 4, rope_key: rope}
                    config = {"text_config": text} if nested else text
                    config["architectures"] = ["Qwen3_5ForConditionalGeneration" if nested else "Qwen3_5ForCausalLM"]
                    if language_only is not None:
                        config["language_model_only"] = language_only
                    (model / "config.json").write_text(json.dumps(config))
                    result = subprocess.run([sys.argv[1], str(model)], text=True, capture_output=True, check=True)
                    expected = int(not language_only and mrope is not None)
                    assert f"is_mrope_enabled={expected}" in result.stdout, (config, result.stdout)
    for extra, priced in (({"mtp_num_hidden_layers": 1}, "1"),
                          ({"mtp_num_hidden_layers": 1, "num_nextn_predict_layers": 2}, "1")):
        config = {"architectures": ["Qwen3_5ForConditionalGeneration"],
                  "text_config": {"full_attention_interval": 4, **extra}}
        (model / "config.json").write_text(json.dumps(config))
        result = subprocess.run([sys.argv[1], str(model)], text=True, capture_output=True, check=True)
        assert f"priced_draft_kv_layers={priced}\n" in result.stdout, (config, result.stdout)
print("PASS 36 reference language_model_only/M-RoPE config cases, 2 NEXTN pricing cases")
