"""Fixed sampling batches must stay fixed and incomplete comparisons fail."""
import importlib.util
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

path = Path(__file__).resolve().parents[2] / "tools/upstream_reference/sampling_distribution.py"
spec = importlib.util.spec_from_file_location("sampling_distribution", path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
requests = []


def reply(request, timeout):
    body = json.loads(request.data)
    requests.append(body)
    assert body["text"] == [module.PROMPT] * 4
    return io.BytesIO(json.dumps([{"output_ids": [i]} for i in range(4)]).encode())


with tempfile.TemporaryDirectory() as directory:
    ref = Path(directory) / "reference.json"
    candidate = Path(directory) / "candidate.json"
    args = SimpleNamespace(url="http://unused", n=8, batch_size=4,
                           concurrency=1, config=["temperature"], out=str(ref))
    with patch.object(module.urllib.request, "urlopen", reply):
        assert module.record(args) == 0
    assert len(requests) == 2
    data = json.loads(ref.read_text())
    assert data["configs"]["temperature"]["histogram"] == {str(i): 2 for i in range(4)}
    candidate.write_text(json.dumps(data))
    compare = SimpleNamespace(reference=str(ref), candidate=str(candidate), alpha=.01)
    assert module.compare(compare) == 0
    data["configs"] = {}
    candidate.write_text(json.dumps(data))
    try:
        module.compare(compare)
    except ValueError:
        pass
    else:
        raise AssertionError("missing sampling results were accepted")
    data = json.loads(ref.read_text())
    data['configs']['temperature']['histogram']['0'] -= 1
    candidate.write_text(json.dumps(data))
    try:
        module.compare(compare)
    except ValueError:
        pass
    else:
        raise AssertionError('incomplete histogram was accepted')
    assert module.last_token({'meta_info': {'output_token_logprobs': [[-.1, 42, None]]}}) == 42
print("status=pass")
