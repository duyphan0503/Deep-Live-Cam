import unittest


class LiveOptimizationPolicyTests(unittest.TestCase):
    def test_detection_interval_increases_when_fps_drops(self):
        from modules import benchmark_live

        self.assertEqual(benchmark_live.adaptive_detection_interval(20.0), 7)

    def test_detection_interval_balanced_for_mid_fps(self):
        from modules import benchmark_live

        self.assertEqual(benchmark_live.adaptive_detection_interval(35.0), 5)

    def test_detection_interval_fast_when_fps_high(self):
        from modules import benchmark_live

        self.assertEqual(benchmark_live.adaptive_detection_interval(55.0), 3)


if __name__ == "__main__":
    unittest.main()
