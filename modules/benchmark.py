from typing import Dict, Any


TARGET_AVG_FPS = 60.0
TARGET_P1_FPS = 45.0
MIN_AVG_FPS = 30.0
MIN_P1_FPS = 24.0
WARNING_AVG_FPS = 31.0
WARNING_P1_FPS = 26.0
CRITICAL_CPU_FALLBACK_EVENTS = 3


def evaluate_fps_gate(metrics: Dict[str, float]) -> Dict[str, Any]:
    avg_fps = float(metrics.get("avg_fps", 0.0))
    p1_fps = float(metrics.get("p1_fps", 0.0))

    passes_target = avg_fps >= TARGET_AVG_FPS and p1_fps >= TARGET_P1_FPS
    passes_minimum = avg_fps >= MIN_AVG_FPS and p1_fps >= MIN_P1_FPS

    return {
        "avg_fps": avg_fps,
        "p1_fps": p1_fps,
        "passes_target": passes_target,
        "passes_minimum": passes_minimum,
    }


def format_fps_report(metrics: Dict[str, float]) -> str:
    result = evaluate_fps_gate(metrics)
    target_status = "PASS" if result["passes_target"] else "FAIL"
    minimum_status = "PASS" if result["passes_minimum"] else "FAIL"
    runtime_mode = metrics.get("runtime_mode")
    fallback_events = int(metrics.get("fallback_events", 0))

    warnings = []
    if result["avg_fps"] < WARNING_AVG_FPS or result["p1_fps"] < WARNING_P1_FPS:
        warnings.append("WARNING: FPS_NEAR_LIMIT")
    if fallback_events >= 1:
        warnings.append("WARNING: VRAM_PRESSURE")
    if runtime_mode == "cpu_fallback" and fallback_events >= CRITICAL_CPU_FALLBACK_EVENTS:
        warnings.append("CRITICAL: CPU_FALLBACK_PERSISTENT")

    mode_line = f"runtime_mode={runtime_mode}\n" if runtime_mode else ""
    fallback_line = f"fallback_events={fallback_events}\n"
    warning_lines = "\n".join(warnings)
    warning_block = f"{warning_lines}\n" if warning_lines else ""

    return (
        f"avg_fps={result['avg_fps']:.2f}, p1_fps={result['p1_fps']:.2f}\n"
        f"{mode_line}"
        f"{fallback_line}"
        f"{warning_block}"
        f"TARGET_60FPS: {target_status}\n"
        f"MINIMUM_30FPS: {minimum_status}"
    )
