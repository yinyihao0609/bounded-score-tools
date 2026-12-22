"""Synthetic examples only. Run with python -m unittest -v."""

import copy
import math
import unittest

from bounded_score import rerank


def item(i, z=0.0):
    return dict(candidate_id=f"p{i:03d}", raw_logit=z,
                score=1 / (1 + math.exp(-z)), box=(i, 5, 6, 3))


class ScoreTests(unittest.TestCase):
    def test_empty_scan(self):
        self.assertEqual(rerank([], {}), [])

    def test_order_changes_without_moving_boxes(self):
        cases = [item(1, .2), item(2, -.3)]
        original = copy.deepcopy(cases)
        out = rerank(cases, {"p001": [-1] * 8, "p002": [1] * 8})
        self.assertEqual([r["stage1_rank"] for r in out], [2, 1])
        self.assertEqual([r["box"] for r in out], [r["box"] for r in cases[::-1]])
        self.assertEqual(original, cases)

    def test_average_before_tanh(self):
        row = rerank([item(1)], {"p001": [8] + [0] * 7})[0]
        self.assertEqual(row["z_3d"], 1)
        self.assertAlmostEqual(row["z_final"], 1.5 * math.tanh(.5))
        self.assertAlmostEqual(row["score"], 1 / (1 + math.exp(-row["z_final"])))

    def test_bounds_and_zero_mean(self):
        for value in (-100, -1, 0, 1, 100):
            row = rerank([item(1)], {"p001": [value] * 8})[0]
            self.assertLessEqual(abs(row["z_final"]), 1.5)
        self.assertEqual(rerank([item(1)], {"p001": [1, -1] * 4})[0]["score"], .5)

    def test_ties_and_bypass_at_rank_49(self):
        rows = [item(i) for i in range(49, 0, -1)]
        rows[0]["raw_logit"] = -1e-9  # Preserve the original rounded score.
        out = rerank(rows, {f"p{i:03d}": [-1] * 8 for i in range(1, 49)})
        self.assertEqual(sum(r["refined"] for r in out), 48)
        self.assertEqual(out[0]["candidate_id"], "p049")
        self.assertIsNone(out[0]["z_3d"])
        self.assertEqual(out[0]["score"], .5)
        self.assertEqual(out[0]["raw_logit"], -1e-9)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            rerank([item(1), item(1)], {})
        with self.assertRaises(KeyError):
            rerank([item(1)], {})
        for views in ([0] * 7, [math.nan] * 8):
            with self.assertRaises(ValueError):
                rerank([item(1)], {"p001": views})
        with self.assertRaises(ValueError):
            rerank([item(i) for i in range(301)], {})


if __name__ == "__main__":
    unittest.main()
