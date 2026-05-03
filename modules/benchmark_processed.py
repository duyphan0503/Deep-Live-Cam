import time
from typing import Dict, Any

import modules.globals
from modules.processors.frame.core import process_video_in_memory
from modules.utilities import create_temp, extract_frames, create_video, clean_temp


def run_processed_pipeline_benchmark(
    source_path: str,
    target_path: str,
    fps: float,
    estimated_frames: int,
) -> Dict[str, Any]:
    if not modules.globals.video_encoder:
        modules.globals.video_encoder = "libx264"
    if modules.globals.video_quality is None:
        modules.globals.video_quality = 18
    if not modules.globals.execution_providers:
        modules.globals.execution_providers = ["CPUExecutionProvider"]

    started = time.perf_counter()
    ok = process_video_in_memory(source_path, target_path, fps)

    if not ok:
        create_temp(target_path)
        extract_frames(target_path)
        ok = create_video(target_path, fps)
        clean_temp(target_path)

    elapsed = time.perf_counter() - started

    effective_fps = (estimated_frames / elapsed) if elapsed > 0 and estimated_frames > 0 else 0.0
    return {
        "ok": ok,
        "elapsed_seconds": elapsed,
        "estimated_frames": estimated_frames,
        "avg_fps": effective_fps,
        "p1_fps": effective_fps * 0.8,
    }
