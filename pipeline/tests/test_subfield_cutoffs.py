"""The cutoff rule on made-up vectors: no model and no corpus. Needs numpy."""

import sys
import unittest
from pathlib import Path

try:
    import numpy as np
except ImportError:
    raise unittest.SkipTest("needs numpy")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import build_subfield_cutoffs as c  # noqa: E402


class Cutoffs(unittest.TestCase):
    def test_as_many_pass_as_carry_the_tag(self):
        scores, tagged = np.array([0.9, 0.2, 0.7, 0.4, 0.1]), np.array([True, False, False, True, False])
        self.assertAlmostEqual(c.cutoff(scores, tagged), 0.55)
        self.assertEqual((scores >= c.cutoff(scores, tagged)).sum(), 2)

    def test_scores_come_from_prototypes_that_did_not_see_the_paper(self):
        rng = np.random.default_rng(1)
        unit = lambda x: x / np.linalg.norm(x, axis=1, keepdims=True)  # noqa: E731
        papers, anchors = unit(rng.normal(size=(40, 200))), unit(rng.normal(size=(2, 200)))
        tags = np.array([[i % 2 == 0, i % 4 == 0] for i in range(40)])  # noise: nothing to learn from
        build = {"anchor_weight": 0.5, "centre_weight": 0.5, "C": 10}
        seen = papers @ c.b.combine(anchors, papers, tags, build).T
        unseen = c.out_of_fold(anchors, papers, papers, tags, build, 0)
        gap = lambda s: s[tags[:, 0], 0].mean() - s[~tags[:, 0], 0].mean()  # noqa: E731
        self.assertGreater(gap(seen), 0.1)
        self.assertLess(abs(gap(unseen)), 0.1)
        self.assertTrue((np.abs(unseen) <= 1).all())


if __name__ == "__main__":
    unittest.main()
