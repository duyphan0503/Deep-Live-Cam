import unittest


class FPSBenchmarkGateTests(unittest.TestCase):
    def test_passes_target_60fps_gate(self):
        from modules import benchmark

        metrics = {"avg_fps": 61.2, "p1_fps": 46.0}
        result = benchmark.evaluate_fps_gate(metrics)

        self.assertTrue(result["passes_target"])
        self.assertTrue(result["passes_minimum"])

    def test_falls_back_to_minimum_gate_when_target_not_met(self):
        from modules import benchmark

        metrics = {"avg_fps": 34.8, "p1_fps": 25.1}
        result = benchmark.evaluate_fps_gate(metrics)

        self.assertFalse(result["passes_target"])
        self.assertTrue(result["passes_minimum"])

    def test_fails_minimum_gate_below_30fps_threshold(self):
        from modules import benchmark

        metrics = {"avg_fps": 28.0, "p1_fps": 23.0}
        result = benchmark.evaluate_fps_gate(metrics)

        self.assertFalse(result["passes_target"])
        self.assertFalse(result["passes_minimum"])


if __name__ == "__main__":
    unittest.main()
