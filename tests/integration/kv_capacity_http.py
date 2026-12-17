"""Check the effective KV capacity of an externally launched, sized server."""
import json
import os
import urllib.request


def main():
    url = os.environ.get("QVAC_GRID_TEST_KV_CAPACITY_URL")
    expected = os.environ.get("QVAC_GRID_TEST_KV_CAPACITY_TOKENS")
    if not url or not expected:
        print("QVAC_GRID_TEST_SKIPPED: set KV_CAPACITY_URL and KV_CAPACITY_TOKENS")
        return 77
    expected = int(expected)
    assert expected > 0
    with urllib.request.urlopen(url.rstrip("/") + "/server_info", timeout=30) as response:
        info = json.load(response)
    assert info["max_total_tokens"] == expected, info
    assert info["max_total_num_tokens"] == expected, (
        "effective KV capacity was clamped despite the qualified memory budget", info)
    request = urllib.request.Request(url.rstrip("/") + "/generate",
        data=json.dumps(dict(text="Explain why the sky appears blue.",
            sampling_params=dict(temperature=0, max_new_tokens=8, ignore_eos=True))).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=600) as response:
        result = json.load(response)
    assert len(result["output_ids"]) == 8, result
    print("PASS requested/effective KV capacity and serving")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
