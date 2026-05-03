#!/usr/bin/env python3

import argparse
import sys

from modules.benchmark import evaluate_fps_gate, format_fps_report
from modules.benchmark_live import collect_live_fps_metrics


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--duration", type=float, default=10.0)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=540)
    parser.add_argument("--fps", type=int, default=60)
    parser.add_argument("--raw-capture", action="store_true", default=False)
    args = parser.parse_args()

    metrics = collect_live_fps_metrics(
        camera_index=args.camera_index,
        duration_seconds=args.duration,
        width=args.width,
        height=args.height,
        fps=args.fps,
    )

    if args.raw_capture:
        print("MODE: RAW_CAPTURE")
    else:
        print("MODE: LIVE_PIPELINE_BASELINE")

    if not metrics.get("ok"):
        print(metrics.get("error", "Unknown camera error"))
        return 2

    report = format_fps_report(metrics)
    print(report)

    gate = evaluate_fps_gate(metrics)
    return 0 if gate["passes_minimum"] else 1


if __name__ == "__main__":
    sys.exit(main())
