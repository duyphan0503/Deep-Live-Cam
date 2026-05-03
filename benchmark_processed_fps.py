#!/usr/bin/env python3

import argparse
import sys

from modules.benchmark import evaluate_fps_gate, format_fps_report
from modules.benchmark_processed import run_processed_pipeline_benchmark
from modules.utilities import estimate_frame_count, detect_fps


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--fps", type=float, default=0.0)
    args = parser.parse_args()

    fps = args.fps if args.fps > 0 else (detect_fps(args.target) or 30.0)
    estimated_frames = estimate_frame_count(args.target, fps)

    metrics = run_processed_pipeline_benchmark(
        source_path=args.source,
        target_path=args.target,
        fps=fps,
        estimated_frames=estimated_frames,
    )

    if not metrics.get("ok"):
        print("Processed pipeline benchmark failed")
        return 2

    print(format_fps_report(metrics))
    gate = evaluate_fps_gate(metrics)
    return 0 if gate["passes_minimum"] else 1


if __name__ == "__main__":
    sys.exit(main())
