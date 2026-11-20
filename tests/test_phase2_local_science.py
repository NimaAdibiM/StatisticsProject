"""Small, independent fixtures for user-approved Phase 2 scientific extensions."""
import math,sys
from pathlib import Path
from unittest import TestCase
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from phase2.local_science import _moments,_relation,APPROVALS

class ApprovedLocalScienceFixtures(TestCase):
    def test_all_scientific_decisions_recorded(self):
        self.assertEqual(set(APPROVALS),set(range(1,17)))

    def test_empirical_and_sample_variance_distinct(self):
        got=_moments([0,2,4])
        self.assertEqual((got['mean'],got['variance_n'],got['sample_variance_n_minus_1']),
                         (2,8/3,4))

    def test_weighted_moments_not_unweighted(self):
        got=_moments([0,4],[3,1])
        self.assertAlmostEqual(got['mean'],1)
        self.assertAlmostEqual(got['variance_n'],3)
        self.assertIsNone(got['sample_variance_n_minus_1'])

    def test_signed_covariance_and_correlations(self):
        a=_relation([0,1,2],[0,2,4])
        self.assertAlmostEqual(a['covariance'],4/3)
        self.assertAlmostEqual(a['correlation_descriptive'],1)
        b=_relation([0,1,2],[4,2,0])
        self.assertAlmostEqual(b['covariance'],-4/3)
        self.assertAlmostEqual(b['correlation_descriptive'],-1)

    def test_weighted_covariance_hand_calculation(self):
        got=_relation([0,4],[0,8],[3,1])
        self.assertAlmostEqual(got['covariance'],6)
        self.assertAlmostEqual(got['correlation_descriptive'],1)

    def test_invalid_weights_and_nonfinite_rejected(self):
        for weights in ([0,1],[-1,1],[math.nan,1]):
            with self.assertRaises(ValueError):_moments([1,3],weights)
        with self.assertRaises(ValueError):_relation([1,math.inf],[2,3])

    def test_constant_covariance_defined_correlation_undefined(self):
        got=_relation([3,3,3],[1,2,3])
        self.assertEqual(got['covariance'],0)
        self.assertIsNone(got['correlation_descriptive'])
