"""CPU-only tests of organizer scoring math."""
import unittest
from benchmark.holdout_scoring import compute_official_score, trace_points


class ScoringTest(unittest.TestCase):
    def test_parity_and_saturation(self):
        self.assertEqual(trace_points(100.0, 100.0, True), 10.0)
        self.assertEqual(trace_points(150.0, 100.0, True), 15.0)
        self.assertEqual(trace_points(200.0, 100.0, True), 20.0)
        self.assertEqual(trace_points(1000.0, 100.0, False), 0.0)

    def test_partial_exactness_and_family_weighting(self):
        rec = {"base_metric_ms": 100.0, "opt_metric_ms": 50.0,
               "total_requests": 4, "exact_requests": 4,
               "all_exact": True, "guard_passed": True,
               "points_20": 0.0, "is_pressure": False}
        data = [rec, {**rec, "exact_requests": 3, "all_exact": False},
                {**rec, "is_pressure": True}]
        score = compute_official_score(data)
        self.assertAlmostEqual(score["correctness_30"], 27.5)
        self.assertEqual(score["burst_20"], 10.0)
        self.assertEqual(score["pressure_20"], 20.0)
        self.assertEqual(score["simulated_total_70"], 57.5)

    def test_guard_failure(self):
        record = {"base_metric_ms": 200, "opt_metric_ms": 50,
                  "total_requests": 4, "exact_requests": 4,
                  "all_exact": True, "guard_passed": False,
                  "is_pressure": True}
        score = compute_official_score([record])
        self.assertEqual(score["pressure_20"], 0.0)
        self.assertEqual(score["correctness_30"], 30.0)


if __name__ == "__main__":
    unittest.main()
