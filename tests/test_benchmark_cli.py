import subprocess
import unittest


class BenchmarkCLITests(unittest.TestCase):
    def test_cli_prints_report_for_given_metrics(self):
        cmd = [
            "./venv/bin/python",
            "benchmark_fps.py",
            "--avg-fps",
            "62",
            "--p1-fps",
            "46",
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)

        self.assertEqual(result.returncode, 0)
        self.assertIn("TARGET_60FPS: PASS", result.stdout)
        self.assertIn("MINIMUM_30FPS: PASS", result.stdout)

    def test_cli_returns_nonzero_when_minimum_fails(self):
        cmd = [
            "./venv/bin/python",
            "benchmark_fps.py",
            "--avg-fps",
            "28",
            "--p1-fps",
            "23",
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("MINIMUM_30FPS: FAIL", result.stdout)


if __name__ == "__main__":
    unittest.main()
