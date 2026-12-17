import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location('corpus', Path(__file__).parents[2] /
                                             'tools/benchmark/freeze_token_corpus.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


class CorpusTest(unittest.TestCase):
    def test_reproducible_varied_exact_lengths(self):
        encode = lambda text: list(text.encode())
        rows = list(m.corpus_rows(encode, 16, 1024, 7))
        self.assertEqual(rows, list(m.corpus_rows(encode, 16, 1024, 7)))
        self.assertEqual({len(row['input_ids']) for row in rows}, {1024})
        self.assertEqual(len({row['sha256'] for row in rows}), 16)
        self.assertNotEqual(rows, list(m.corpus_rows(encode, 16, 1024, 8)))

    def test_explicit_cache_workloads(self):
        rows = [dict(input_ids=list(range(i * 1000, i * 1000 + 128))) for i in range(32)]
        prompt = lambda index, cache: m.workload_prompt(rows, index, 128, cache, 4)
        self.assertEqual(prompt(0, 'repeated'), prompt(4, 'repeated'))
        self.assertNotEqual(prompt(0, 'miss'), prompt(4, 'miss'))
        self.assertEqual(prompt(0, 'shared-prefix')[:96], prompt(4, 'shared-prefix')[:96])
        self.assertNotEqual(prompt(0, 'shared-prefix')[96:], prompt(4, 'shared-prefix')[96:])
        with self.assertRaises(ValueError): m.workload_prompt(rows, 0, 129, 'miss', 4)


unittest.main()
