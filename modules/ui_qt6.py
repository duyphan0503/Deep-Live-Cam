from typing import Callable
import glob
import os
import queue
import threading
import importlib

import cv2
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

import modules.globals
import modules.ui as tk_ui
from modules.utilities import is_image, is_video
from modules.video_capture import VideoCapturer
from modules.processors.frame.core import get_frame_processors_modules
from modules.face_analyser import get_one_face, get_many_faces
from modules.benchmark_live import adaptive_detection_interval
import time

_APP = None
_STATUS_LABEL = None
_PREVIEW_LABEL = None
_TIMER = None
_CAP = None
_CAMERA_INDEX = 0
_CAMERA_LIST = []
_LIVE_SWAP_ENABLED = False
_SOURCE_FACE = None
_LAST_SOURCE_PATH = None
_CACHED_TARGET_FACE = None
_CACHED_MANY_FACES = None
_DET_COUNT = 0
_DET_INTERVAL = 5
_PREV_TIME = 0.0
_FRAME_COUNT = 0
_FPS = 0.0
_HEAVY_COUNT = 0
_HEAVY_INTERVAL = 1
_CAPTURE_QUEUE = None
_PROCESSED_QUEUE = None
_STOP_EVENT = None
_CAPTURE_THREAD = None
_PROCESS_THREAD = None
_LAST_FRAME = None
_LIVE_WIDTH = 960
_LIVE_HEIGHT = 540
_LIVE_FPS = 60
_LIVE_PROFILE_STEP = 0
_PROFILE_SWITCH_COOLDOWN_SEC = 3.0
_LAST_PROFILE_SWITCH_AT = 0.0
_OOM_RECOVERY_UNTIL = 0.0
_MIRROR_ENABLED = True
_SWAP_MODEL_FILE = "inswapper_128.onnx"
_ENHANCER_MODEL_FILE = ""
_MODEL_TO_ENHANCER = {}
_ENHANCER_TO_MODEL = {}


def update_status(text: str) -> None:
    if _STATUS_LABEL is not None:
        _STATUS_LABEL.setText(text)


def _to_pixmap(frame):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    image = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888)
    return QPixmap.fromImage(image)


def _set_preview_from_path(path: str) -> None:
    if not path:
        return
    image = None
    if is_image(path):
        image = cv2.imread(path)
    elif is_video(path):
        cap = cv2.VideoCapture(path)
        ok, image = cap.read()
        cap.release()
        if not ok:
            return
    if image is not None:
        _PREVIEW_LABEL.setPixmap(_to_pixmap(image))


def _start_live() -> None:
    global _CAP, _TIMER, _CAPTURE_QUEUE, _PROCESSED_QUEUE, _STOP_EVENT, _CAPTURE_THREAD, _PROCESS_THREAD
    if _CAP is not None:
        return

    if _CAMERA_INDEX is None:
        update_status("No camera available")
        return

    _CAP = VideoCapturer(_CAMERA_INDEX)
    if not _CAP.start(_LIVE_WIDTH, _LIVE_HEIGHT, _LIVE_FPS):
        update_status("Failed to start camera")
        _CAP = None
        return

    _CAPTURE_QUEUE = queue.Queue(maxsize=2)
    _PROCESSED_QUEUE = queue.Queue(maxsize=2)
    _STOP_EVENT = threading.Event()

    _CAPTURE_THREAD = threading.Thread(target=_capture_thread_func, daemon=True)
    _PROCESS_THREAD = threading.Thread(target=_processing_thread_func, daemon=True)
    _CAPTURE_THREAD.start()
    _PROCESS_THREAD.start()

    _TIMER = QTimer()
    _TIMER.timeout.connect(_tick)
    _TIMER.start(16)
    update_status("Live preview started")


def _set_live_profile_for_fps() -> None:
    global _LIVE_WIDTH, _LIVE_HEIGHT, _LIVE_FPS, _LIVE_PROFILE_STEP
    if _FPS < 12.0:
        _LIVE_PROFILE_STEP = 2
    elif _FPS < 20.0:
        _LIVE_PROFILE_STEP = 1
    else:
        _LIVE_PROFILE_STEP = 0

    if _LIVE_PROFILE_STEP == 2:
        _LIVE_WIDTH, _LIVE_HEIGHT, _LIVE_FPS = 640, 360, 30
    elif _LIVE_PROFILE_STEP == 1:
        _LIVE_WIDTH, _LIVE_HEIGHT, _LIVE_FPS = 960, 540, 45
    else:
        _LIVE_WIDTH, _LIVE_HEIGHT, _LIVE_FPS = 960, 540, 60


def _restart_live_with_profile() -> None:
    if _CAP is None:
        return
    _stop_live()
    _start_live()


def _stop_live() -> None:
    global _CAP, _TIMER, _STOP_EVENT, _CAPTURE_THREAD, _PROCESS_THREAD
    global _CAPTURE_QUEUE, _PROCESSED_QUEUE, _LAST_FRAME

    if _TIMER is not None:
        _TIMER.stop()
        _TIMER = None

    if _STOP_EVENT is not None:
        _STOP_EVENT.set()

    if _CAPTURE_THREAD is not None:
        _CAPTURE_THREAD.join(timeout=1.0)
        _CAPTURE_THREAD = None
    if _PROCESS_THREAD is not None:
        _PROCESS_THREAD.join(timeout=1.0)
        _PROCESS_THREAD = None

    if _CAP is not None:
        _CAP.release()
        _CAP = None

    _STOP_EVENT = None
    _CAPTURE_QUEUE = None
    _PROCESSED_QUEUE = None
    _LAST_FRAME = None


def _apply_adaptive_live_policy() -> None:
    global _HEAVY_INTERVAL, _LAST_PROFILE_SWITCH_AT, _LIVE_PROFILE_STEP, _LIVE_WIDTH, _LIVE_HEIGHT, _LIVE_FPS

    now = time.time()

    if now < _OOM_RECOVERY_UNTIL:
        _HEAVY_INTERVAL = 4
    elif _FPS < 20.0:
        _HEAVY_INTERVAL = 3
    elif _FPS < 30.0:
        _HEAVY_INTERVAL = 2
    else:
        _HEAVY_INTERVAL = 1

    prev_step = _LIVE_PROFILE_STEP
    _set_live_profile_for_fps()

    if _LIVE_SWAP_ENABLED and _FPS < 12.0:
        if modules.globals.fp_ui.get("face_enhancer", False) or modules.globals.fp_ui.get("face_enhancer_gpen256", False) or modules.globals.fp_ui.get("face_enhancer_gpen512", False):
            modules.globals.fp_ui["face_enhancer"] = False
            modules.globals.fp_ui["face_enhancer_gpen256"] = False
            modules.globals.fp_ui["face_enhancer_gpen512"] = False
            update_status("Adaptive policy: Enhancer disabled to stabilize FPS")

    if prev_step != _LIVE_PROFILE_STEP and _CAP is not None:
        if now - _LAST_PROFILE_SWITCH_AT >= _PROFILE_SWITCH_COOLDOWN_SEC:
            _LAST_PROFILE_SWITCH_AT = now
            update_status(f"Adaptive policy: switched live profile to {_LIVE_WIDTH}x{_LIVE_HEIGHT}@{_LIVE_FPS}")
            _restart_live_with_profile()
        else:
            _LIVE_PROFILE_STEP = prev_step
            if _LIVE_PROFILE_STEP == 2:
                _LIVE_WIDTH, _LIVE_HEIGHT, _LIVE_FPS = 640, 360, 30
            elif _LIVE_PROFILE_STEP == 1:
                _LIVE_WIDTH, _LIVE_HEIGHT, _LIVE_FPS = 960, 540, 45
            else:
                _LIVE_WIDTH, _LIVE_HEIGHT, _LIVE_FPS = 960, 540, 60


def _safe_queue_get(q):
    if q is None:
        return None
    try:
        return q.get_nowait()
    except queue.Empty:
        return None


def _safe_queue_put(q, item) -> None:
    if q is None:
        return
    try:
        q.put_nowait(item)
    except queue.Full:
        try:
            q.get_nowait()
        except queue.Empty:
            pass
        try:
            q.put_nowait(item)
        except queue.Full:
            pass


def _tick_frame_schedule() -> None:
    if _TIMER is not None:
        _TIMER.start(16)


def _tick_update_preview(frame) -> None:
    if frame is not None:
        display_frame = cv2.flip(frame, 1) if _MIRROR_ENABLED else frame
        if modules.globals.show_fps:
            cv2.putText(display_frame, f"FPS: {_FPS:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        _PREVIEW_LABEL.setPixmap(_to_pixmap(display_frame))


def _tick_update_adaptive_policy() -> None:
    _apply_adaptive_live_policy()


def _tick_next_frame() -> None:
    global _LAST_FRAME
    frame = _safe_queue_get(_PROCESSED_QUEUE)
    if frame is not None:
        _LAST_FRAME = frame
    _tick_update_preview(_LAST_FRAME)
    _tick_update_adaptive_policy()
    _tick_frame_schedule()


def _tick() -> None:
    _tick_next_frame()


def _process_live_frame(frame, frame_processors):
    global _LAST_SOURCE_PATH, _SOURCE_FACE, _CACHED_TARGET_FACE, _CACHED_MANY_FACES
    global _DET_COUNT, _DET_INTERVAL, _HEAVY_COUNT, _OOM_RECOVERY_UNTIL

    processed = frame

    if _LIVE_SWAP_ENABLED:
        if modules.globals.source_path and modules.globals.source_path != _LAST_SOURCE_PATH:
            _LAST_SOURCE_PATH = modules.globals.source_path
            src = cv2.imread(modules.globals.source_path)
            _SOURCE_FACE = get_one_face(src) if src is not None else None

        _DET_COUNT += 1
        if _DET_COUNT % max(1, _DET_INTERVAL) == 0:
            if modules.globals.many_faces:
                _CACHED_TARGET_FACE = None
                _CACHED_MANY_FACES = get_many_faces(processed)
            else:
                _CACHED_TARGET_FACE = get_one_face(processed)
                _CACHED_MANY_FACES = None

        _HEAVY_COUNT += 1
        run_heavy = (_HEAVY_COUNT % max(1, _HEAVY_INTERVAL) == 0)

        for frame_processor in frame_processors:
            name = getattr(frame_processor, "NAME", "")
            if name == "DLC.FACE-SWAPPER":
                if _SOURCE_FACE is None:
                    continue
                swapped_bboxes = []
                if modules.globals.many_faces and _CACHED_MANY_FACES:
                    result = processed.copy()
                    for t_face in _CACHED_MANY_FACES:
                        result = frame_processor.swap_face(_SOURCE_FACE, t_face, result)
                        if hasattr(t_face, "bbox") and t_face.bbox is not None:
                            swapped_bboxes.append(t_face.bbox.astype(int))
                    processed = result
                elif _CACHED_TARGET_FACE is not None:
                    processed = frame_processor.swap_face(_SOURCE_FACE, _CACHED_TARGET_FACE, processed)
                    if hasattr(_CACHED_TARGET_FACE, "bbox") and _CACHED_TARGET_FACE.bbox is not None:
                        swapped_bboxes.append(_CACHED_TARGET_FACE.bbox.astype(int))
                if run_heavy:
                    try:
                        processed = frame_processor.apply_post_processing(processed, swapped_bboxes)
                    except Exception as e:
                        if "Failed to allocate memory" in str(e):
                            _OOM_RECOVERY_UNTIL = time.time() + 5.0
                            modules.globals.fp_ui["face_enhancer"] = False
                            modules.globals.fp_ui["face_enhancer_gpen256"] = False
                            modules.globals.fp_ui["face_enhancer_gpen512"] = False
                            update_status("OOM detected: enhancer disabled for stability")
                        else:
                            raise
            elif name == "DLC.FACE-ENHANCER" and modules.globals.fp_ui.get("face_enhancer", False):
                if run_heavy:
                    try:
                        processed = frame_processor.process_frame(None, processed)
                    except Exception as e:
                        if "Failed to allocate memory" in str(e):
                            _OOM_RECOVERY_UNTIL = time.time() + 5.0
                            modules.globals.fp_ui["face_enhancer"] = False
                            modules.globals.fp_ui["face_enhancer_gpen256"] = False
                            modules.globals.fp_ui["face_enhancer_gpen512"] = False
                            update_status("OOM detected: enhancer disabled for stability")
                        else:
                            raise
            elif name == "DLC.FACE-ENHANCER-GPEN256" and modules.globals.fp_ui.get("face_enhancer_gpen256", False):
                if run_heavy:
                    try:
                        processed = frame_processor.process_frame(None, processed)
                    except Exception as e:
                        if "Failed to allocate memory" in str(e):
                            _OOM_RECOVERY_UNTIL = time.time() + 5.0
                            modules.globals.fp_ui["face_enhancer"] = False
                            modules.globals.fp_ui["face_enhancer_gpen256"] = False
                            modules.globals.fp_ui["face_enhancer_gpen512"] = False
                            update_status("OOM detected: enhancer disabled for stability")
                        else:
                            raise
            elif name == "DLC.FACE-ENHANCER-GPEN512" and modules.globals.fp_ui.get("face_enhancer_gpen512", False):
                if run_heavy:
                    try:
                        processed = frame_processor.process_frame(None, processed)
                    except Exception as e:
                        if "Failed to allocate memory" in str(e):
                            _OOM_RECOVERY_UNTIL = time.time() + 5.0
                            modules.globals.fp_ui["face_enhancer"] = False
                            modules.globals.fp_ui["face_enhancer_gpen256"] = False
                            modules.globals.fp_ui["face_enhancer_gpen512"] = False
                            update_status("OOM detected: enhancer disabled for stability")
                        else:
                            raise

    return processed


def _update_live_fps(processed):
    global _PREV_TIME, _FRAME_COUNT, _FPS, _DET_INTERVAL
    now = time.time()
    _FRAME_COUNT += 1
    if _PREV_TIME == 0.0:
        _PREV_TIME = now
    elif now - _PREV_TIME >= 0.5:
        _FPS = _FRAME_COUNT / (now - _PREV_TIME)
        _FRAME_COUNT = 0
        _PREV_TIME = now
        _DET_INTERVAL = adaptive_detection_interval(_FPS)

    if modules.globals.show_fps:
        cv2.putText(processed, f"FPS: {_FPS:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    return processed


def _processing_thread_func() -> None:
    frame_processors = get_frame_processors_modules(modules.globals.frame_processors)

    while _STOP_EVENT is not None and not _STOP_EVENT.is_set():
        try:
            frame = _CAPTURE_QUEUE.get(timeout=0.05)
        except queue.Empty:
            continue

        processed = _process_live_frame(frame, frame_processors)
        processed = _update_live_fps(processed)
        _safe_queue_put(_PROCESSED_QUEUE, processed)


def _capture_thread_func() -> None:
    while _STOP_EVENT is not None and not _STOP_EVENT.is_set():
        ret, frame = _CAP.read()
        if not ret or frame is None:
            continue
        _safe_queue_put(_CAPTURE_QUEUE, frame)


def _discover_cameras(max_devices: int = 3):
    device_paths = sorted(glob.glob("/dev/video*")) if os.name != "nt" else []
    if device_paths:
        indexed = []
        for path in device_paths[:max_devices]:
            name = os.path.basename(path)
            if name.startswith("video") and name[5:].isdigit():
                idx = int(name[5:])
                indexed.append((idx, f"Camera {idx}"))
        return indexed

    cameras = []
    for idx in range(max_devices):
        cap = cv2.VideoCapture(idx)
        if cap.isOpened():
            cameras.append((idx, f"Camera {idx}"))
        cap.release()
    return cameras


def _start_swap_live(start: Callable[[], None]) -> None:
    global _LIVE_SWAP_ENABLED, _SOURCE_FACE

    if not modules.globals.source_path:
        update_status("Please select a source image first")
        return

    source_frame = cv2.imread(modules.globals.source_path)
    if source_frame is None:
        update_status("Failed to read source image")
        return

    _SOURCE_FACE = get_one_face(source_frame)
    if _SOURCE_FACE is None:
        update_status("No face detected in source image")
        return

    modules.globals.simple_map = {
        "source_faces": [_SOURCE_FACE],
        "target_embeddings": [],
    }

    if _CAP is None:
        _start_live()
        if _CAP is None:
            return

    _LIVE_SWAP_ENABLED = True
    update_status("Live face swap started")


def _stop_swap_live() -> None:
    global _LIVE_SWAP_ENABLED
    _LIVE_SWAP_ENABLED = False
    update_status("Live face swap stopped")


def _destroy_all(destroy: Callable[[], None]) -> None:
    _stop_swap_live()
    _stop_live()
    destroy()


def _list_model_files():
    models_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
    if not os.path.isdir(models_dir):
        return []
    return sorted([f for f in os.listdir(models_dir) if f.lower().endswith(".onnx")])


def _reset_frame_processor_models() -> None:
    global _SWAP_MODEL_FILE, _ENHANCER_MODEL_FILE

    try:
        fs = importlib.import_module("modules.processors.frame.face_swapper")
        fs.FACE_SWAPPER = None
        fs.MODEL_FILE_OVERRIDE = _SWAP_MODEL_FILE
    except Exception:
        pass

    enhancer_modules = [
        "modules.processors.frame.face_enhancer",
        "modules.processors.frame.face_enhancer_gpen256",
        "modules.processors.frame.face_enhancer_gpen512",
    ]
    for module_name in enhancer_modules:
        try:
            m = importlib.import_module(module_name)
            if hasattr(m, "FACE_ENHANCER"):
                m.FACE_ENHANCER = None
            if hasattr(m, "ENHANCER"):
                m.ENHANCER = None
            if _ENHANCER_MODEL_FILE:
                m.MODEL_FILE_OVERRIDE = _ENHANCER_MODEL_FILE
            elif hasattr(m, "MODEL_FILE_OVERRIDE"):
                m.MODEL_FILE_OVERRIDE = ""
        except Exception:
            continue


def _select_source() -> None:
    initial_path = modules.globals.source_path or ""
    initial_dir = os.path.dirname(initial_path) if initial_path else ""
    path, _ = QFileDialog.getOpenFileName(None, "Select source image", initial_dir)
    if path:
        modules.globals.source_path = path
        tk_ui.save_last_paths("switch_states.json", modules.globals.source_path, modules.globals.target_path)
        _set_preview_from_path(path)
        update_status("Source selected")


def _select_target() -> None:
    initial_path = modules.globals.target_path or ""
    initial_dir = os.path.dirname(initial_path) if initial_path else ""
    path, _ = QFileDialog.getOpenFileName(None, "Select target image/video", initial_dir)
    if path:
        modules.globals.target_path = path
        tk_ui.save_last_paths("switch_states.json", modules.globals.source_path, modules.globals.target_path)
        _set_preview_from_path(path)
        update_status("Target selected")


def _swap_paths() -> None:
    modules.globals.source_path, modules.globals.target_path = modules.globals.target_path, modules.globals.source_path
    tk_ui.save_last_paths("switch_states.json", modules.globals.source_path, modules.globals.target_path)
    _set_preview_from_path(modules.globals.target_path or modules.globals.source_path)
    update_status("Source/target swapped")


def _select_output_path() -> bool:
    if is_image(modules.globals.target_path):
        path, _ = QFileDialog.getSaveFileName(None, "Save output image", "output.png")
    elif is_video(modules.globals.target_path):
        path, _ = QFileDialog.getSaveFileName(None, "Save output video", "output.mp4")
    else:
        path = ""
    if not path:
        return False
    modules.globals.output_path = path
    return True


def _start_process(start: Callable[[], None]) -> None:
    if not modules.globals.source_path:
        update_status("Please select a source image first")
        return
    if not modules.globals.target_path:
        update_status("Please select a target image or video first")
        return
    if not _select_output_path():
        update_status("Please choose output path")
        return
    start()


def init(start: Callable[[], None], destroy: Callable[[], None], lang: str):
    global _APP, _STATUS_LABEL, _PREVIEW_LABEL, _CAMERA_INDEX, _CAMERA_LIST, _MIRROR_ENABLED
    _APP = QApplication.instance() or QApplication([])
    tk_ui.load_switch_states()
    if not hasattr(modules.globals, "live_mirror") or modules.globals.live_mirror is None:
        modules.globals.live_mirror = True
    else:
        modules.globals.live_mirror = bool(modules.globals.live_mirror)
    _MIRROR_ENABLED = bool(modules.globals.live_mirror)
    tk_ui.save_switch_states()

    window = QWidget()
    window.setWindowTitle("Deep Live Cam (PyQt6)")

    root = QVBoxLayout()
    grid = QGridLayout()

    _PREVIEW_LABEL = QLabel("Preview")
    _PREVIEW_LABEL.setMinimumSize(640, 360)
    root.addWidget(_PREVIEW_LABEL)

    btn_source = QPushButton("Select Source")
    btn_source.clicked.connect(_select_source)
    btn_target = QPushButton("Select Target")
    btn_target.clicked.connect(_select_target)
    btn_swap = QPushButton("↔")
    btn_swap.clicked.connect(_swap_paths)
    grid.addWidget(btn_source, 0, 0)
    grid.addWidget(btn_swap, 0, 1)
    grid.addWidget(btn_target, 0, 2)

    keep_fps = QCheckBox("Keep fps")
    keep_fps.setChecked(bool(modules.globals.keep_fps))
    keep_fps.stateChanged.connect(lambda _: (setattr(modules.globals, "keep_fps", keep_fps.isChecked()), tk_ui.save_switch_states()))
    keep_audio = QCheckBox("Keep audio")
    keep_audio.setChecked(bool(modules.globals.keep_audio))
    keep_audio.stateChanged.connect(lambda _: (setattr(modules.globals, "keep_audio", keep_audio.isChecked()), tk_ui.save_switch_states()))
    keep_frames = QCheckBox("Keep frames")
    keep_frames.setChecked(bool(modules.globals.keep_frames))
    keep_frames.stateChanged.connect(lambda _: (setattr(modules.globals, "keep_frames", keep_frames.isChecked()), tk_ui.save_switch_states()))
    many_faces = QCheckBox("Many faces")
    many_faces.setChecked(bool(modules.globals.many_faces))
    many_faces.stateChanged.connect(lambda _: (setattr(modules.globals, "many_faces", many_faces.isChecked()), tk_ui.save_switch_states()))
    map_faces = QCheckBox("Map faces")
    map_faces.setChecked(bool(modules.globals.map_faces))
    map_faces.stateChanged.connect(lambda _: (setattr(modules.globals, "map_faces", map_faces.isChecked()), tk_ui.save_switch_states()))
    show_fps = QCheckBox("Show FPS")
    show_fps.setChecked(bool(modules.globals.show_fps))
    show_fps.stateChanged.connect(lambda _: (setattr(modules.globals, "show_fps", show_fps.isChecked()), tk_ui.save_switch_states()))
    live_mirror = QCheckBox("Mirror Camera")
    live_mirror.setChecked(bool(getattr(modules.globals, "live_mirror", False)))
    live_mirror.stateChanged.connect(lambda _: (globals().__setitem__("_MIRROR_ENABLED", live_mirror.isChecked()), setattr(modules.globals, "live_mirror", live_mirror.isChecked()), tk_ui.save_switch_states(), update_status(f"Mirror {'ON' if live_mirror.isChecked() else 'OFF'}")))
    color_fix = QCheckBox("Fix Blueish Cam")
    color_fix.setChecked(bool(modules.globals.color_correction))
    color_fix.stateChanged.connect(lambda _: (setattr(modules.globals, "color_correction", color_fix.isChecked()), tk_ui.save_switch_states()))

    grid.addWidget(keep_fps, 1, 0)
    grid.addWidget(keep_audio, 1, 1)
    grid.addWidget(keep_frames, 1, 2)
    grid.addWidget(many_faces, 1, 3)
    grid.addWidget(map_faces, 2, 0)
    grid.addWidget(show_fps, 2, 1)
    grid.addWidget(live_mirror, 2, 2)
    grid.addWidget(color_fix, 2, 3)

    model_files = _list_model_files()
    swap_models = [m for m in model_files if "inswapper" in m.lower()]
    enhancer_models = [m for m in model_files if m.lower() != "inswapper_128.onnx" and "inswapper" not in m.lower()]

    swap_model_combo = QComboBox()
    swap_model_combo.addItems(swap_models or ["inswapper_128.onnx"])

    enhancer = QComboBox()
    enhancer.addItems(["None"] + enhancer_models)

    def on_swap_model(text: str):
        global _SWAP_MODEL_FILE
        _SWAP_MODEL_FILE = text
        _reset_frame_processor_models()
        update_status(f"Swap model: {text}")

    def on_enhancer(text: str):
        global _ENHANCER_MODEL_FILE
        modules.globals.fp_ui["face_enhancer"] = text != "None"
        modules.globals.fp_ui["face_enhancer_gpen256"] = False
        modules.globals.fp_ui["face_enhancer_gpen512"] = False
        _ENHANCER_MODEL_FILE = "" if text == "None" else text
        _reset_frame_processor_models()
        tk_ui.save_switch_states()
        update_status(f"Enhancer model: {text}")

    swap_model_combo.currentTextChanged.connect(on_swap_model)
    enhancer.currentTextChanged.connect(on_enhancer)
    grid.addWidget(QLabel("Swap Model"), 3, 0)
    grid.addWidget(swap_model_combo, 3, 1, 1, 2)
    grid.addWidget(QLabel("Enhancer Model"), 4, 0)
    grid.addWidget(enhancer, 4, 1, 1, 2)

    if swap_models:
        _SWAP_MODEL_FILE = swap_models[0]
        _reset_frame_processor_models()

    if enhancer_models:
        current_enhancer = next((m for m in enhancer_models if m in {"gfpgan-1024.onnx", "GFPGANv1.4.onnx", "GPEN-BFR-256.onnx", "GPEN-BFR-512.onnx"}), enhancer_models[0])
        enhancer.setCurrentText(current_enhancer)
        on_enhancer(current_enhancer)
    else:
        enhancer.setCurrentText("None")
        on_enhancer("None")

    opacity = QSlider(Qt.Orientation.Horizontal)
    opacity.setRange(0, 100)
    opacity.setValue(int(float(getattr(modules.globals, "opacity", 1.0)) * 100))
    opacity.valueChanged.connect(lambda v: (setattr(modules.globals, "opacity", v / 100.0), tk_ui.save_switch_states()))

    sharpness = QSlider(Qt.Orientation.Horizontal)
    sharpness.setRange(0, 50)
    sharpness.setValue(int(float(getattr(modules.globals, "sharpness", 0.0)) * 10))
    sharpness.valueChanged.connect(lambda v: (setattr(modules.globals, "sharpness", v / 10.0), tk_ui.save_switch_states()))

    mouth_mask = QSlider(Qt.Orientation.Horizontal)
    mouth_mask.setRange(0, 100)
    mouth_mask.setValue(int(float(getattr(modules.globals, "mouth_mask_size", 0.0))))
    mouth_mask.valueChanged.connect(lambda v: (setattr(modules.globals, "mouth_mask_size", float(v)), setattr(modules.globals, "mouth_mask", v > 0), tk_ui.save_switch_states()))

    grid.addWidget(QLabel("Transparency"), 5, 0)
    grid.addWidget(opacity, 5, 1, 1, 3)
    grid.addWidget(QLabel("Sharpness"), 6, 0)
    grid.addWidget(sharpness, 6, 1, 1, 3)
    grid.addWidget(QLabel("Mouth Mask"), 7, 0)
    grid.addWidget(mouth_mask, 7, 1, 1, 3)

    camera_label = QLabel("Select Camera")
    camera_combo = QComboBox()
    _CAMERA_LIST = _discover_cameras(3)
    if _CAMERA_LIST:
        camera_combo.addItems([name for _, name in _CAMERA_LIST])
        _CAMERA_INDEX = _CAMERA_LIST[0][0]

        def on_cam_change(name: str):
            for idx, cam_name in _CAMERA_LIST:
                if name == cam_name:
                    globals()['_CAMERA_INDEX'] = idx
                    return

        camera_combo.currentTextChanged.connect(on_cam_change)
    else:
        _CAMERA_INDEX = None
        camera_combo.addItem("No cameras found")
        camera_combo.setEnabled(False)

    grid.addWidget(camera_label, 8, 0)
    grid.addWidget(camera_combo, 8, 1, 1, 2)

    root.addLayout(grid)

    _STATUS_LABEL = QLabel("Ready")
    root.addWidget(_STATUS_LABEL)

    actions = QHBoxLayout()
    btn_preview = QPushButton("Preview")
    btn_preview.clicked.connect(lambda: _set_preview_from_path(modules.globals.target_path or modules.globals.source_path))
    btn_live = QPushButton("Live Preview")
    btn_live.clicked.connect(_start_live)
    btn_start = QPushButton("Start")
    btn_start.clicked.connect(lambda: _start_process(start))
    btn_swap_live = QPushButton("Live Swap")
    btn_swap_live.clicked.connect(lambda: _start_swap_live(start))
    btn_stop_swap = QPushButton("Stop Swap")
    btn_stop_swap.clicked.connect(_stop_swap_live)
    btn_destroy = QPushButton("Destroy")
    btn_destroy.clicked.connect(lambda: _destroy_all(destroy))

    actions.addWidget(btn_preview)
    actions.addWidget(btn_live)
    actions.addWidget(btn_swap_live)
    actions.addWidget(btn_stop_swap)
    actions.addWidget(btn_start)
    actions.addWidget(btn_destroy)
    root.addLayout(actions)

    window.setLayout(root)
    if modules.globals.source_path:
        update_status(f"Ready (last source: {os.path.basename(modules.globals.source_path)})")
    _set_preview_from_path(modules.globals.source_path or modules.globals.target_path)
    return window



def run_event_loop(window) -> None:
    window.show()
    _APP.exec()

    opacity = QSlider(Qt.Orientation.Horizontal)
    opacity.setRange(0, 100)
    opacity.setValue(int(float(getattr(modules.globals, "opacity", 1.0)) * 100))
    opacity.valueChanged.connect(lambda v: (setattr(modules.globals, "opacity", v / 100.0), tk_ui.save_switch_states()))

    sharpness = QSlider(Qt.Orientation.Horizontal)
    sharpness.setRange(0, 50)
    sharpness.setValue(int(float(getattr(modules.globals, "sharpness", 0.0)) * 10))
    sharpness.valueChanged.connect(lambda v: (setattr(modules.globals, "sharpness", v / 10.0), tk_ui.save_switch_states()))

    mouth_mask = QSlider(Qt.Orientation.Horizontal)
    mouth_mask.setRange(0, 100)
    mouth_mask.setValue(int(float(getattr(modules.globals, "mouth_mask_size", 0.0))))
    mouth_mask.valueChanged.connect(lambda v: (setattr(modules.globals, "mouth_mask_size", float(v)), setattr(modules.globals, "mouth_mask", v > 0), tk_ui.save_switch_states()))

    grid.addWidget(QLabel("Transparency"), 4, 0)
    grid.addWidget(opacity, 4, 1, 1, 3)
    grid.addWidget(QLabel("Sharpness"), 5, 0)
    grid.addWidget(sharpness, 5, 1, 1, 3)
    grid.addWidget(QLabel("Mouth Mask"), 6, 0)
    grid.addWidget(mouth_mask, 6, 1, 1, 3)

    camera_label = QLabel("Select Camera")
    camera_combo = QComboBox()
    _CAMERA_LIST = _discover_cameras(3)
    if _CAMERA_LIST:
        camera_combo.addItems([name for _, name in _CAMERA_LIST])
        _CAMERA_INDEX = _CAMERA_LIST[0][0]

        def on_cam_change(name: str):
            for idx, cam_name in _CAMERA_LIST:
                if name == cam_name:
                    globals()['_CAMERA_INDEX'] = idx
                    return

        camera_combo.currentTextChanged.connect(on_cam_change)
    else:
        _CAMERA_INDEX = None
        camera_combo.addItem("No cameras found")
        camera_combo.setEnabled(False)

    grid.addWidget(camera_label, 7, 0)
    grid.addWidget(camera_combo, 7, 1, 1, 2)

    root.addLayout(grid)

    _STATUS_LABEL = QLabel("Ready")
    root.addWidget(_STATUS_LABEL)

    actions = QHBoxLayout()
    btn_preview = QPushButton("Preview")
    btn_preview.clicked.connect(lambda: _set_preview_from_path(modules.globals.target_path or modules.globals.source_path))
    btn_live = QPushButton("Live Preview")
    btn_live.clicked.connect(_start_live)
    btn_start = QPushButton("Start")
    btn_start.clicked.connect(lambda: _start_process(start))
    btn_swap_live = QPushButton("Live Swap")
    btn_swap_live.clicked.connect(lambda: _start_swap_live(start))
    btn_stop_swap = QPushButton("Stop Swap")
    btn_stop_swap.clicked.connect(_stop_swap_live)
    btn_destroy = QPushButton("Destroy")
    btn_destroy.clicked.connect(lambda: _destroy_all(destroy))

    actions.addWidget(btn_preview)
    actions.addWidget(btn_live)
    actions.addWidget(btn_swap_live)
    actions.addWidget(btn_stop_swap)
    actions.addWidget(btn_start)
    actions.addWidget(btn_destroy)
    root.addLayout(actions)

    window.setLayout(root)
    if modules.globals.source_path:
        update_status(f"Ready (last source: {os.path.basename(modules.globals.source_path)})")
    _set_preview_from_path(modules.globals.source_path or modules.globals.target_path)
    return window


def run_event_loop(window) -> None:
    window.show()
    _APP.exec()
