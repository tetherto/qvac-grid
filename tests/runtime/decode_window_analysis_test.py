"""The reported HTTP decode window must not be confused with steady decode."""
import importlib.util
from pathlib import Path
import unittest

SCRIPT = (Path(__file__).resolve().parents[2] / "tools" / "benchmark" /
          "analyze_decode_window.py")
spec = importlib.util.spec_from_file_location("decode_window_analysis", SCRIPT)
analysis = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analysis)


def wave(first=(1., 2.)):
    rows = [dict(token_times=[t, 3., 4., 5., 6.], output_ids=[1, 2, 3, 4, 5],
                 ttft=t) for t in first]
    return dict(requests=rows, seconds=6.1)


class DecodeWindowTest(unittest.TestCase):
    def test_earlier_first_token_only_penalizes_original_window(self):
        early = analysis.analyze_wave(wave((.5, 2.)))
        late = analysis.analyze_wave(wave((1.5, 2.)))
        self.assertGreater(early["original_window_ms"], late["original_window_ms"])
        self.assertEqual(early["aligned_tps"], late["aligned_tps"])
        self.assertEqual(early["completion_ms"], late["completion_ms"])
        self.assertEqual(early["aligned_output_tokens"], 4)  # tokens 3 and 4, two rows
        self.assertEqual(early["aligned_tps"], 2.)

    def test_cohorts_have_no_full_concurrency_decode_score(self):
        value = wave()
        value["requests"][1].update(token_times=[7., 8., 9., 10., 11.], ttft=7.)
        value["seconds"] = 11.1
        result = analysis.analyze_wave(value)
        self.assertFalse(result["full_batch_lockstep"])
        self.assertNotIn("aligned_tps", result)

    def test_coalesced_tokens_are_not_lockstep_evidence(self):
        value = wave()
        value["requests"][0]["token_times"][2] = 3.
        self.assertFalse(analysis.analyze_wave(value)["full_batch_lockstep"])

    def test_invalid_clock_order_rejected(self):
        value = wave()
        value["requests"][0]["token_times"][2] = 2.
        with self.assertRaises(AssertionError):
            analysis.analyze_wave(value)

    def test_missing_output_rejected(self):
        value = wave()
        value["requests"][0]["output_ids"].pop()
        with self.assertRaises(AssertionError):
            analysis.analyze_wave(value)

    def test_decode_slowdown_is_not_hidden(self):
        value = wave()
        for row in value["requests"]:
            row["token_times"][2:] = [5., 7., 9.]
        value["seconds"] = 9.1
        self.assertEqual(analysis.analyze_wave(value)["aligned_tps"], 1.)


if __name__ == "__main__":
    unittest.main()
