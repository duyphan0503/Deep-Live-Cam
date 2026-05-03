#!/usr/bin/env python3

import argparse
import sys

from modules.benchmark import evaluate_fps_gate, format_fps_report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--avg-fps", type=float, required=True)
    parser.add_argument("--p1-fps", type=float, required=True)
    args = parser.parse_args()

    metrics = {"avg_fps": args.avg_fps, "p1_fps": args.p1_fps}
    result = evaluate_fps_gate(metrics)
    print(format_fps_report(metrics))

    return 0 if result["passes_minimum"] else 1


if __name__ == "__main__":
    sys.exit(main())
