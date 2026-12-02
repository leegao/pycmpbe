"""Offline unit tests for the corpus sweep & edit-distance dashboard module."""
from __future__ import annotations

import json
import os
import unittest

from mali_r54p3_cmpbe.verify.sweep import evaluate_corpus, levenshtein_seq

FIXTURE_PATH = os.path.join(os.path.dirname(__file__), "fixtures", "probes_snapshot.json")


class TestCorpusSweep(unittest.TestCase):
    def test_levenshtein_seq(self):
        self.assertEqual(levenshtein_seq(["a", "b", "c"], ["a", "b", "c"]), 0)
        self.assertEqual(levenshtein_seq(["a", "b", "c"], ["a", "x", "c"]), 1)
        self.assertEqual(levenshtein_seq(["a", "b"], ["a", "b", "c", "d"]), 2)

    def test_evaluate_probes_corpus(self):
        with open(FIXTURE_PATH) as f:
            snap = json.load(f)
        metrics = evaluate_corpus("probes/", 14, snap)
        self.assertEqual(len(metrics), 3)
        for m in metrics:
            self.assertEqual(m.runnable, 13)
            self.assertEqual(m.exact, 13)
            self.assertEqual(m.exact_pct, 100.0)
            self.assertEqual(m.ed_mean, 0.0)
            self.assertEqual(m.sim_p50, 100.0)


if __name__ == "__main__":
    unittest.main()
