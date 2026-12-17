"""Published weights through upstream backbone/attention and the native draft runner.

Independent name/stack loading is a fixture boundary for the TP1 nn.Linear
oracle. Native uses its production checkpoint loader. Inputs are synthetic
embeddings and target captures; this is not target/draft serving qualification.
"""
import json
from pathlib import Path
import subprocess
import tempfile


def run_checkpoint(root, checkpoint, model_cls, config_cls, write_tensors,
                   binary, manifest, torch, block_forward=False):
    from safetensors import safe_open
    from dflash_paged_fixtures import prepare_paged_fixture

    config = json.loads((checkpoint / "config.json").read_text())
    model = model_cls(config_cls(**config))
    block = config["dflash_config"]["block_size"]
    model.set_block_size(block)
    # Read only the target draft's existing files; never write into an asset.
    index_path = checkpoint / "model.safetensors.index.json"
    if index_path.is_file():
        index = json.loads(index_path.read_text())["weight_map"]
    else:
        index = {}
        for shard in sorted(checkpoint.glob("*.safetensors")):
            with safe_open(shard, framework="pt", device="cpu") as f:
                for key in f.keys():
                    assert key not in index, key
                    index[key] = shard.name

    def tensor(name):
        with safe_open(checkpoint / index[name], framework="pt", device="cpu") as f:
            return f.get_tensor(name)

    # Every parameter of the chosen model must be present. The block-forward
    # variant includes the published selector as well as the backbone.
    for name, param in model.named_parameters():
        if ".qkv_proj." in name:
            parts = [name.replace("qkv_proj", part + "_proj") for part in ("q", "k", "v")]
        elif ".gate_up_proj." in name:
            parts = [name.replace("gate_up_proj", part + "_proj") for part in ("gate", "up")]
        else:
            parts = [name]
        param.copy_(torch.cat([tensor(part) for part in parts], dim=0))

    with tempfile.TemporaryDirectory(prefix="dflash-checkpoint-") as directory:
        directory = Path(directory)
        for bs, window in ((1, None), (8, None), (1, 3), (8, 3)) if block_forward else ((1, None), (8, None)):
            case = directory / (str(bs) + ("-compact" if window else ""))
            case.mkdir()
            case_config = dict(config, fixture_block_forward=block_forward, fixture_window=window)
            (case / "config.json").write_text(json.dumps(case_config))
            if block_forward:
                # The target/head is an explicit small-vocabulary boundary;
                # the draft and replicated selector use published weights.
                from types import SimpleNamespace as NS
                head = torch.randn(257, config["hidden_size"]) * .025
                model.lm_head = NS(weight=head, tp_size=1, org_vocab_size=257)
            for version in range(3):
                batch, positions, values, caches = prepare_paged_fixture(
                    root, model, bs, block, version, torch, window=window, verify=block_forward)
                hidden = torch.randn(bs * block, config["hidden_size"]) * .1
                result = model(None, positions, batch, input_embeds=hidden.clone()).hidden_states
                values.update(hidden=hidden, positions=positions, output=result,
                              block=torch.tensor([block], dtype=torch.int64))
                if block_forward:
                    anchors = torch.randint(0, 257, (bs,), dtype=torch.int64)
                    hs = result.view(bs, block, -1)[:, 1:]
                    ids, unary = model.compute_candidates(hs.reshape(-1, hs.shape[-1]))
                    ids = ids.view(bs, block - 1, -1)
                    scores = model.candidate_selector.build_lattice(candidate_ids=ids,
                        unary_logits=unary.view_as(ids), hidden_states=hs, anchor_token_ids=anchors)
                    tokens, q = model.candidate_selector.sample_path(candidate_ids=ids, scores=scores,
                        uniforms=torch.rand(bs, block - 1, dtype=torch.float32),
                        temperatures=torch.ones(bs, dtype=torch.float32),
                        greedy_mask=torch.ones(bs, dtype=torch.bool))
                    values.update(block_anchors=anchors, block_head=head, block_candidates=ids,
                        block_q=q, block_tokens=torch.cat((anchors[:, None], tokens), 1))
                for i, cache in enumerate(caches):
                    values[f"paged_k.{i}"] = cache.k.clone()
                    values[f"paged_v.{i}"] = cache.v.clone()
                output = case / str(version)
                output.mkdir()
                write_tensors(output / "fixture.safetensors", values)
                if version == 0:
                    (output / "weights").symlink_to(checkpoint.resolve(), target_is_directory=True)
        del model
        torch.cuda.empty_cache()
        subprocess.run([binary, manifest, str(directory)], check=True)
    print("4 full-checkpoint block/selector fixtures" if block_forward else
          "2 full-checkpoint C1/C8 draft runner fixtures: hidden/KV exact eager and changed-input graph replay")
    return 0
