#!/usr/bin/env python3
"""Prevent model-specific DSpark engines and dependencies in the shared worker."""
from pathlib import Path

root = Path(__file__).resolve().parents[2]
shared = (root / 'src/speculative/dspark_worker.cpp').read_text()
contract = (root / 'include/qvac_grid/speculative/dspark_worker.h').read_text()
model = (root / 'src/models/deepseek_v41/deepseek_v41_dspark_worker.cpp').read_text()
assert 'DSparkWorker::speculative_round' in shared
assert 'ModelRunner& target_runner()' in contract
assert 'ModelRunner& draft_runner()' in contract
# HiCache: the worker's device pools are the target's (they pack the DSpark
# draft pool).
assert 'get_hicache_device_pools() const override { return target_->get_hicache_device_pools(); }' in contract
assert 'models/' not in shared and 'Deepseek' not in shared and 'V41' not in shared
assert 'speculative_round' not in model
kernels = (root / 'include/qvac_grid/models/deepseek_v4/deepseek_dspark_kernels.h').read_text()
assert 'dspark_verify_mixed_probs' in kernels  # kernel adapter, no local verifier
assert 'class DeepseekDSparkKernels final : public DSparkKernelOps' in kernels
assert 'class DeepseekV41DSparkBackend final : public DSparkModelHooks' in model
assert 'DeepseekDSparkKernels ops_;' in model
# V4 supplies hooks to the same worker; it has no round engine of its own.
v4 = (root / 'src/models/deepseek_v4/deepseek_v4_dspark_worker.cpp').read_text()
v4_worker = (root / 'src/models/deepseek_v4/deepseek_v4_tp_model_worker.cpp').read_text()
assert 'class DeepseekV4DSparkBackend final : public DSparkModelHooks' in v4
assert 'DeepseekDSparkKernels ops_;' in v4
assert 'speculative_round' not in v4
for removed in ('dspark_greedy_round', 'dspark_sampled_round', 'DeepseekV4DSparkWorker',
                'build_dflash_verify_target_probs', 'apply_dspark_grammar_tree_mask'):
    assert removed not in v4_worker, removed
assert not (root / 'src/models/deepseek_v41/deepseek_v41_dspark_argmax.cpp').exists()
print('DSpark orchestration and row argmax are shared; model hooks retain typed state')

assert 'stage_sampling(step_temperatures)' in shared
assert 'proposal_=tail_(output_,batch_,step_temperatures_)' in shared
assert 'accepted_=verify_tail_(output_,batch_,commit_gate_)' in shared
assert 'if(!folded)hooks_->inject_draft' in shared

transport=(root/'src/distributed/vocab_gather.cpp').read_text()
assert 'models/' not in transport and 'Deepseek' not in transport and 'V41' not in transport
assert '(*target_.draft_vocab_gather_)(x)' in model
