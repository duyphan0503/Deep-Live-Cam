import time
from typing import Dict, List, Any

from modules.video_capture import VideoCapturer
from modules.processors.frame._onnx_enhancer import (
    get_runtime_mode,
    get_fallback_event_count,
    reset_fallback_event_count,
)


def adaptive_detection_interval(current_fps: float) -> int:
    if current_fps < 30.0:
        return 7
    if current_fps < 50.0:
        return 5
    return 3


def compute_metrics_from_frame_times(frame_times: List[float]) -> Dict[str, float]:
    if not frame_times:
        return {"avg_fps": 0.0, "p1_fps": 0.0}

    positive = [t for t in frame_times if t > 0]
    if not positive:
        return {"avg_fps": 0.0, "p1_fps": 0.0}

    avg_frame_time = sum(positive) / len(positive)
    avg_fps = 1.0 / avg_frame_time if avg_frame_time > 0 else 0.0

    sorted_times = sorted(positive)
    p99_index = max(0, int(len(sorted_times) * 0.99) - 1)
    p99_frame_time = sorted_times[p99_index]
    p1_fps = 1.0 / p99_frame_time if p99_frame_time > 0 else 0.0

    return {"avg_fps": avg_fps, "p1_fps": p1_fps}


def collect_live_fps_metrics(
    camera_index: int,
    duration_seconds: float,
    width: int = 960,
    height: int = 540,
    fps: int = 60,
    include_frames: bool = False,
) -> Dict[str, Any]:
    reset_fallback_event_count()
    cap = VideoCapturer(camera_index)
    if not cap.start(width, height, fps):
        return {"ok": False, "error": "Failed to start camera", "avg_fps": 0.0, "p1_fps": 0.0}

    frame_times: List[float] = []
    last = time.perf_counter()
    end_time = last + duration_seconds

    try:
        while time.perf_counter() < end_time:
            ret, frame = cap.read()
            now = time.perf_counter()
            if ret and frame is not None:
                frame_times.append(now - last)
            last = now
    finally:
        cap.release()

    metrics = compute_metrics_from_frame_times(frame_times)
    return {
        "ok": True,
        "frames": len(frame_times),
        "duration_seconds": duration_seconds,
        "runtime_mode": get_runtime_mode(),
        "fallback_events": get_fallback_event_count(),
        **metrics,
    }
