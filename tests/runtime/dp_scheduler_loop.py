"""CPU scheduler integration; generated tokenizer, no checkpoint or GPU."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

with tempfile.TemporaryDirectory(prefix="dp-scheduler-", dir=os.environ["TMPDIR"]) as directory:
    model = Path(directory)
    # Byte-level BPE; IDs used by the scripted worker are ordinary ASCII.
    vocab = {chr(i): i for i in range(32, 127)}
    vocab.update({f"<unused{i}>": i for i in list(range(32)) + [127]})
    tokenizer = dict(version="1.0", truncation=None, padding=None,
                     added_tokens=[], normalizer=dict(type="NFC"),
                     pre_tokenizer=dict(type="Sequence", pretokenizers=[
                         dict(type="Split", pattern=dict(Regex=r"\p{N}|[^\s]+"), behavior="Isolated", invert=False),
                         dict(type="ByteLevel", add_prefix_space=False, trim_offsets=True, use_regex=False)]),
                     post_processor=None, decoder=dict(type="ByteLevel", add_prefix_space=False,
                                                       trim_offsets=True, use_regex=True),
                     model=dict(type="BPE", vocab=vocab, merges=[], dropout=None,
                                unk_token=None, continuing_subword_prefix=None,
                                end_of_word_suffix=None, fuse_unk=False, byte_fallback=False))
    (model / "tokenizer.json").write_text(json.dumps(tokenizer))
    (model / "tokenizer_config.json").write_text(json.dumps(dict(tokenizer_class="PreTrainedTokenizerFast")))
    (model / "config.json").write_text(json.dumps(dict(vocab_size=128)))
    (model / "generation_config.json").write_text("{}")
    subprocess.run([sys.argv[1], str(model)], check=True, timeout=110)
