import unittest


class FPSBenchmarkReportTests(unittest.TestCase):
    def test_report_marks_target_pass(self):
        from modules import benchmark

        report = benchmark.format_fps_report({"avg_fps": 62.0, "p1_fps": 46.2})

        self.assertIn("TARGET_60FPS: PASS", report)
        self.assertIn("MINIMUM_30FPS: PASS", report)

    def test_report_marks_minimum_only_pass(self):
        from modules import benchmark

        report = benchmark.format_fps_report({"avg_fps": 34.0, "p1_fps": 25.0})

        self.assertIn("TARGET_60FPS: FAIL", report)
        self.assertIn("MINIMUM_30FPS: PASS", report)

    def test_report_marks_minimum_fail(self):
        from modules import benchmark

        report = benchmark.format_fps_report({"avg_fps": 28.0, "p1_fps": 23.5})

        self.assertIn("TARGET_60FPS: FAIL", report)
        self.assertIn("MINIMUM_30FPS: FAIL", report)

    def test_report_warns_when_near_limit(self):
        from modules import benchmark

        report = benchmark.format_fps_report({"avg_fps": 30.5, "p1_fps": 25.9})

        self.assertIn("WARNING: FPS_NEAR_LIMIT", report)

    def test_report_warns_on_vram_pressure(self):
        from modules import benchmark

        report = benchmark.format_fps_report({"avg_fps": 33.0, "p1_fps": 27.0, "runtime_mode": "normal", "fallback_events": 1})

        self.assertIn("WARNING: VRAM_PRESSURE", report)

    def test_report_critical_on_persistent_cpu_fallback(self):
        from modules import benchmark

        report = benchmark.format_fps_report({"avg_fps": 31.0, "p1_fps": 26.0, "runtime_mode": "cpu_fallback", "fallback_events": 3})

        self.assertIn("CRITICAL: CPU_FALLBACK_PERSISTENT", report)


if __name__ == "__main__":
    unittest.main()
