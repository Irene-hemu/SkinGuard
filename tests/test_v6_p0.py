import unittest
import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score
from scripts.v6_p0_stats import metrics, weights
from scripts.v6_p0_replay import decide, fuse, route


class P0Test(unittest.TestCase):
    def test_example(self):
        p = fuse(0.3, 0.4, 0.65, 0.7, 0.15, 0.15)
        self.assertAlmostEqual(p, 0.4175)
        self.assertAlmostEqual(fuse(0.3, 0.4, 0.65, 0.7, 0, 0), 0.305)
        self.assertEqual(route(p, 0.305, 0.35, True), (True, True))
        self.assertEqual(route(p, 0.305, 0.35, False), (True, True))

    def test_boundaries(self):
        self.assertEqual(route(0.3, 0.29, 0.3, True), (True, True))
        self.assertEqual(route(0.299, 0.3, 0.3, True), (True, True))
        self.assertEqual(route(0.299, 0.3, 0.3, False), (True, False))
        self.assertEqual(route(0.1, 0.2, 0.3, True), (False, False))
        self.assertEqual(route(0.65, 0.6, 0.3, True), (False, True))
        self.assertEqual(route(0.9, 0.2, 0.3, True), (True, True))

    def test_missing(self):
        self.assertAlmostEqual(fuse(0.3, 0.4, np.nan, np.nan, 0.15, 0.15), 0.305)
        self.assertAlmostEqual(fuse(0.3, 0.4, np.nan, 0.7, 0.15, 0.15), 0.365)
        self.assertAlmostEqual(fuse(0.3, 0.4, 0.7, np.nan, 0.15, 0.15), 0.365)
        self.assertAlmostEqual(fuse(0.5, 0.5, 0.9, 0.1, 0.15, 0.15), 0.5)
        self.assertRaises(ValueError, fuse, 0.3, 0.4, 1.2, 0.5, 0.1, 0.1)
        self.assertRaises(ValueError, fuse, np.nan, 0.4, 0.5, 0.6, 0.1, 0.1)
        self.assertAlmostEqual(fuse(0.5, 0.5, 0, 1, 0.15, 0.15), 0.5)

    def test_disabled(self):
        x = pd.DataFrame(
            dict(
                B=[0.3, 0.3],
                Q=0.4,
                V=0.9,
                L=0.9,
                t_hard=[0.31, 0.35],
                quality=0.7,
                old=90,
                offset=0,
            )
        )
        np.testing.assert_allclose(decide(x, 15, 15)[1], [0.305, 0.317])
        np.testing.assert_allclose(decide(x, 15, 15, True)[1], [0.485, 0.485])

    def test_bootstrap(self):
        y = np.array([0, 1, 0, 1, 0, 1])
        p = np.array([0.3, 0.3, 0.8, 0.7, 0.3, 0.9])
        w = weights(np.repeat([0, 1], 3))
        assert (w[:, :3].sum(1) == 3).all()
        m = metrics(y, p, p >= 0.5, w)
        for i in range(25):
            if len(set(y[w[i] > 0])) == 2:
                self.assertAlmostEqual(
                    m["auc"][i], roc_auc_score(y, p, sample_weight=w[i])
                )
                self.assertAlmostEqual(
                    m["auprc"][i], average_precision_score(y, p, sample_weight=w[i])
                )
            else:
                self.assertTrue(np.isnan(m["auc"][i]))
