import unittest


class ProcessedBenchmarkMetricsTests(unittest.TestCase):
    def test_effective_fps_computation(self):
        from modules import benchmark_processed

        original = benchmark_processed.process_video_in_memory
        try:
            benchmark_processed.process_video_in_memory = lambda s, t, f: True
            result = benchmark_processed.run_processed_pipeline_benchmark(
                source_path="s.jpg",
                target_path="t.mp4",
                fps=30.0,
                estimated_frames=300,
            )
        finally:
            benchmark_processed.process_video_in_memory = original

        self.assertTrue(result["ok"])
        self.assertGreaterEqual(result["avg_fps"], 0.0)
        self.assertAlmostEqual(result["p1_fps"], result["avg_fps"] * 0.8)


if __name__ == "__main__":
    unittest.main()
