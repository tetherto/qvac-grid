"""A later failed rank must stop peers that are still waiting in collectives."""
import subprocess
import sys
import unittest

from model_load_tp import wait_for_ranks


class RankFailureTest(unittest.TestCase):
    def test_later_failure_terminates_waiting_peer(self):
        children = [
            subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"]),
            subprocess.Popen([sys.executable, "-c", "raise SystemExit(7)"]),
        ]
        with self.assertRaisesRegex(RuntimeError, "rank 1 exited with 7"):
            wait_for_ranks(children, timeout=5)
        self.assertIsNotNone(children[0].returncode)
        self.assertEqual(children[1].returncode, 7)

    def test_success(self):
        children = [subprocess.Popen([sys.executable, "-c", "pass"]) for _ in range(2)]
        wait_for_ranks(children, timeout=5)
        self.assertEqual([p.returncode for p in children], [0, 0])


if __name__ == "__main__":
    unittest.main()
