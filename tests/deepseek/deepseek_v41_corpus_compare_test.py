import importlib.util
from pathlib import Path

path = Path(__file__).resolve().parents[2]/'tools/upstream_reference/v41_trace/compare_corpus.py'
spec = importlib.util.spec_from_file_location('compare_corpus', path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
reference = {0: ([1], [2,3,4]), 1: ([5], [6,7,8])}
candidate = {0: ([1], [2,9,4]), 1: ([5], [6,7,8])}
result = module.compare(reference, candidate)
assert result['first_divergence'] == [1,3]
assert result['first_divergence_mean'] == 2
assert result['first_divergence_median'] == 3  # historical U5 upper median
assert result['matching_tokens'] == 5 and result['total_tokens'] == 6
for malformed in ({0: candidate[0]}, {**candidate, 0: ([9], [2,9,4])},
                  {**candidate, 0: ([1], [2,9])}):
    try:
        module.compare(reference, malformed)
    except ValueError:
        pass
    else:
        raise AssertionError('invalid comparison accepted')
print('U5 statistics and coverage rejection checks passed')
