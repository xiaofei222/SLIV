#!/usr/bin/env python3
import random
import unittest

from scripts.context_robust_v3.c3.crmv import select_crmv, shift_context


def candidates(scores_s, scores_c):
    return [
        {
            "candidate_id": f"b{i + 1}",
            "detector_rank": i + 1,
            "bbox_xyxy": [float(i), 1.0, float(i + 2), 3.0],
            "z_SOLO": float(scores_s[i]),
            "z_C5": float(scores_c[i]),
        }
        for i in range(len(scores_s))
    ]


class CRMVTests(unittest.TestCase):
    def test_k_zero_and_one(self):
        self.assertEqual(select_crmv([])["prediction"], "MISSING")
        result = select_crmv(candidates([1.0], [2.0]))
        self.assertEqual(result["prediction"], "b1")
        self.assertEqual(result["solo_argmax"], "b1")
        self.assertEqual(result["c5_argmax"], "b1")

    def test_agreement_preservation(self):
        rng = random.Random(20260922)
        for _ in range(200):
            solo = [rng.uniform(-5, 5) for _ in range(5)]
            c5 = [rng.uniform(-5, 5) for _ in range(5)]
            winner = rng.randrange(5)
            solo[winner] = max(solo) + 1.0
            c5[winner] = max(c5) + 1.0
            rows = candidates(solo, c5)
            result = select_crmv(rows)
            self.assertEqual(result["solo_argmax"], f"b{winner + 1}")
            self.assertEqual(result["c5_argmax"], f"b{winner + 1}")
            self.assertEqual(result["prediction"], f"b{winner + 1}")

    def test_context_shift_invariance(self):
        rows = candidates([1.0, -0.5, 2.0, 0.25], [0.75, 2.5, -1.0, 0.5])
        base = select_crmv(rows)
        shifted = select_crmv(shift_context(rows, solo_shift=91.25, c5_shift=-37.5))
        self.assertEqual(base["prediction"], shifted["prediction"])
        for before, after in zip(base["margins"], shifted["margins"]):
            self.assertEqual(before["candidate_id"], after["candidate_id"])
            self.assertAlmostEqual(before["m_SOLO"], after["m_SOLO"], places=12)
            self.assertAlmostEqual(before["m_C5"], after["m_C5"], places=12)
            self.assertAlmostEqual(before["R"], after["R"], places=12)


if __name__ == "__main__":
    unittest.main()
