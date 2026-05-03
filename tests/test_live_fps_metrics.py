import unittest


class LiveFPSMetricsTests(unittest.TestCase):
    def test_compute_metrics_from_frame_times(self):
        from modules import benchmark_live

        frame_times = [0.016, 0.017, 0.016, 0.020, 0.018]
        metrics = benchmark_live.compute_metrics_from_frame_times(frame_times)

        self.assertGreater(metrics["avg_fps"], 50.0)
        self.assertLess(metrics["avg_fps"], 70.0)
        self.assertGreater(metrics["p1_fps"], 45.0)

    def test_compute_metrics_returns_zero_for_empty_input(self):
        from modules import benchmark_live

        metrics = benchmark_live.compute_metrics_from_frame_times([])

        self.assertEqual(metrics["avg_fps"], 0.0)
        self.assertEqual(metrics["p1_fps"], 0.0)


if __name__ == "__main__":
    unittest.main()
