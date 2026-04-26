import glob
import json
import os
import platform
import queue
import tempfile
import threading
import time
import webbrowser
from typing import Callable

import cv2
import numpy as np
import requests
from PIL import Image, ImageOps
from PyQt6.QtCore import QSettings, Qt, QTimer
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSlider,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)

import modules.globals
import modules.metadata
from modules import globals
from modules.capturer import get_video_frame, get_video_frame_total
from modules.face_analyser import (
    add_blank_map,
    get_many_faces,
    get_one_face,
    get_unique_faces_from_target_image,
    get_unique_faces_from_target_video,
    has_valid_map,
    simplify_maps,
)
from modules.gettext import LanguageManager
from modules.gpu_processing import gpu_cvt_color, gpu_flip, gpu_resize
from modules.processors.frame.core import get_frame_processors_modules
from modules.utilities import has_image_extension, is_image, is_video
from modules.video_capture import VideoCapturer

if platform.system() == "Windows":
    from pygrabber.dshow_graph import FilterGraph

ROOT = None
WINDOW = None
_ = None

PREVIEW_MAX_HEIGHT = 700
PREVIEW_MAX_WIDTH = 1200
PREVIEW_DEFAULT_WIDTH = 640
PREVIEW_DEFAULT_HEIGHT = 360

MAPPER_PREVIEW_MAX_HEIGHT = 100
MAPPER_PREVIEW_MAX_WIDTH = 100

RECENT_DIRECTORY_SOURCE = None
RECENT_DIRECTORY_TARGET = None
RECENT_DIRECTORY_OUTPUT = None

SWITCH_STATE_FILE = "switch_states.json"


class QtMainloopAdapter:
    def __init__(self, app: QApplication):
        self._app = app

    def mainloop(self) -> int:
        return self._app.exec()


def save_switch_states() -> None:
    switch_states = {
        "keep_fps": modules.globals.keep_fps,
        "keep_audio": modules.globals.keep_audio,
        "keep_frames": modules.globals.keep_frames,
        "many_faces": modules.globals.many_faces,
        "map_faces": modules.globals.map_faces,
        "poisson_blend": modules.globals.poisson_blend,
        "color_correction": modules.globals.color_correction,
        "nsfw_filter": modules.globals.nsfw_filter,
        "live_mirror": modules.globals.live_mirror,
        "live_resizable": modules.globals.live_resizable,
        "fp_ui": modules.globals.fp_ui,
        "show_fps": modules.globals.show_fps,
        "mouth_mask": modules.globals.mouth_mask,
        "show_mouth_mask_box": modules.globals.show_mouth_mask_box,
        "mouth_mask_size": modules.globals.mouth_mask_size,
    }
    with open(SWITCH_STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(switch_states, f)


def load_switch_states() -> None:
    try:
        with open(SWITCH_STATE_FILE, "r", encoding="utf-8") as f:
            switch_states = json.load(f)
        modules.globals.keep_fps = switch_states.get("keep_fps", True)
        modules.globals.keep_audio = switch_states.get("keep_audio", True)
        modules.globals.keep_frames = switch_states.get("keep_frames", False)
        modules.globals.many_faces = switch_states.get("many_faces", False)
        modules.globals.map_faces = switch_states.get("map_faces", False)
        modules.globals.poisson_blend = switch_states.get("poisson_blend", False)
        modules.globals.color_correction = switch_states.get("color_correction", False)
        modules.globals.nsfw_filter = switch_states.get("nsfw_filter", False)
        modules.globals.live_mirror = switch_states.get("live_mirror", False)
        modules.globals.live_resizable = switch_states.get("live_resizable", False)
        modules.globals.fp_ui = switch_states.get("fp_ui", {"face_enhancer": False})
        modules.globals.show_fps = switch_states.get("show_fps", False)
        modules.globals.mouth_mask_size = switch_states.get("mouth_mask_size", 0.0)
        modules.globals.mouth_mask = modules.globals.mouth_mask_size > 0
        modules.globals.show_mouth_mask_box = False
    except FileNotFoundError:
        pass


def _numpy_bgr_to_pixmap(frame: np.ndarray) -> QPixmap:
    rgb = gpu_cvt_color(frame, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    bytes_per_line = ch * w
    image = QImage(rgb.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
    return QPixmap.fromImage(image.copy())


def _pil_to_pixmap(image: Image.Image) -> QPixmap:
    if image.mode != "RGB":
        image = image.convert("RGB")
    data = image.tobytes("raw", "RGB")
    qimage = QImage(data, image.width, image.height, image.width * 3, QImage.Format.Format_RGB888)
    return QPixmap.fromImage(qimage.copy())


def fit_image_to_size(image: np.ndarray, width: int, height: int) -> np.ndarray:
    if width is None and height is None:
        return image
    h, w, _ = image.shape
    ratio_h = 0.0
    ratio_w = 0.0
    if width > height:
        ratio_h = height / h
    else:
        ratio_w = width / w
    ratio = max(ratio_w, ratio_h)
    new_size = (int(ratio * w), int(ratio * h))
    return gpu_resize(image, dsize=new_size)


def render_image_preview(image_path: str, size: tuple[int, int]) -> QPixmap:
    image = Image.open(image_path)
    if size:
        image = ImageOps.fit(image, size, Image.LANCZOS)
    return _pil_to_pixmap(image)


def render_video_preview(video_path: str, size: tuple[int, int], frame_number: int = 0) -> QPixmap | None:
    capture = cv2.VideoCapture(video_path)
    if frame_number:
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
    has_frame, frame = capture.read()
    capture.release()
    if not has_frame:
        return None
    image = Image.fromarray(gpu_cvt_color(frame, cv2.COLOR_BGR2RGB))
    if size:
        image = ImageOps.fit(image, size, Image.LANCZOS)
    return _pil_to_pixmap(image)


class FaceMappingDialog(QDialog):
    def __init__(self, parent: QWidget, target_map: list, tr: Callable[[str], str]):
        super().__init__(parent)
        self._ = tr
        self.target_map = target_map
        self.source_labels: dict[int, QLabel] = {}
        self.setWindowTitle(self._("Source x Target Mapper"))
        self.resize(760, 820)

        root_layout = QVBoxLayout(self)
        self.status = QLabel("")

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll_content = QWidget()
        self.grid = QGridLayout(self.scroll_content)
        self.scroll.setWidget(self.scroll_content)

        buttons_layout = QHBoxLayout()
        self.submit_btn = QPushButton(self._("Submit"))
        self.submit_btn.clicked.connect(self._submit)
        buttons_layout.addStretch(1)
        buttons_layout.addWidget(self.submit_btn)

        root_layout.addWidget(self.scroll)
        root_layout.addWidget(self.status)
        root_layout.addLayout(buttons_layout)

        self._build_rows()

    def _build_rows(self) -> None:
        for row, item in enumerate(self.target_map):
            idx = item["id"]
            choose_btn = QPushButton(self._("Select source image"))
            choose_btn.clicked.connect(lambda _checked=False, i=idx: self._pick_source(i))
            self.grid.addWidget(choose_btn, row, 0)

            source_label = QLabel(f"S-{idx}")
            source_label.setFixedSize(MAPPER_PREVIEW_MAX_WIDTH, MAPPER_PREVIEW_MAX_HEIGHT)
            source_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            source_label.setStyleSheet("border: 1px solid #4a4a4a;")
            self.grid.addWidget(source_label, row, 1)
            self.source_labels[idx] = source_label

            x_label = QLabel("X")
            x_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.grid.addWidget(x_label, row, 2)

            target_label = QLabel(f"T-{idx}")
            target_label.setFixedSize(MAPPER_PREVIEW_MAX_WIDTH, MAPPER_PREVIEW_MAX_HEIGHT)
            target_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            target_label.setStyleSheet("border: 1px solid #4a4a4a;")
            self.grid.addWidget(target_label, row, 3)

            target_img = item.get("target", {}).get("cv2")
            if target_img is not None:
                target_label.setPixmap(
                    _numpy_bgr_to_pixmap(target_img).scaled(
                        MAPPER_PREVIEW_MAX_WIDTH,
                        MAPPER_PREVIEW_MAX_HEIGHT,
                        Qt.AspectRatioMode.KeepAspectRatio,
                        Qt.TransformationMode.SmoothTransformation,
                    )
                )

    def _pick_source(self, idx: int) -> None:
        source_path, _filter = QFileDialog.getOpenFileName(
            self,
            self._("select an source image"),
            RECENT_DIRECTORY_SOURCE or "",
            "Images (*.png *.jpg *.jpeg *.gif *.bmp)",
        )
        if not source_path:
            return

        cv2_img = cv2.imread(source_path)
        face = get_one_face(cv2_img)
        if not face:
            self.status.setText(self._("Face could not be detected in last upload!"))
            return

        x_min, y_min, x_max, y_max = face["bbox"]
        crop = cv2_img[int(y_min):int(y_max), int(x_min):int(x_max)]
        self.target_map[idx]["source"] = {"cv2": crop, "face": face}

        self.source_labels[idx].setPixmap(
            _numpy_bgr_to_pixmap(crop).scaled(
                MAPPER_PREVIEW_MAX_WIDTH,
                MAPPER_PREVIEW_MAX_HEIGHT,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )

    def _submit(self) -> None:
        if not has_valid_map():
            self.status.setText(self._("Atleast 1 source with target is required!"))
            return
        self.accept()


class LiveMappingDialog(QDialog):
    def __init__(self, parent: QWidget, target_map: list, tr: Callable[[str], str]):
        super().__init__(parent)
        self._ = tr
        self.target_map = target_map
        self.source_labels: dict[int, QLabel] = {}
        self.target_labels: dict[int, QLabel] = {}

        self.setWindowTitle(self._("Source x Target Mapper"))
        self.resize(900, 820)

        root_layout = QVBoxLayout(self)

        self.status = QLabel("")

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll_content = QWidget()
        self.grid = QGridLayout(self.scroll_content)
        self.scroll.setWidget(self.scroll_content)

        controls = QHBoxLayout()
        add_btn = QPushButton(self._("Add"))
        clear_btn = QPushButton(self._("Clear"))
        submit_btn = QPushButton(self._("Submit"))

        add_btn.clicked.connect(self._add)
        clear_btn.clicked.connect(self._clear)
        submit_btn.clicked.connect(self._submit)

        controls.addWidget(add_btn)
        controls.addWidget(clear_btn)
        controls.addStretch(1)
        controls.addWidget(submit_btn)

        root_layout.addWidget(self.scroll)
        root_layout.addWidget(self.status)
        root_layout.addLayout(controls)

        self._rebuild_rows()

    def _add(self) -> None:
        add_blank_map()
        self._rebuild_rows()
        self.status.setText(self._("Please provide mapping!"))

    def _clear(self) -> None:
        for item in self.target_map:
            item.pop("source", None)
            item.pop("target", None)
        self._rebuild_rows()
        self.status.setText(self._("All mappings cleared!"))

    def _rebuild_rows(self) -> None:
        while self.grid.count():
            child = self.grid.takeAt(0)
            if child and child.widget():
                child.widget().deleteLater()

        self.source_labels.clear()
        self.target_labels.clear()

        for row, item in enumerate(self.target_map):
            idx = item["id"]

            source_btn = QPushButton(self._("Select source image"))
            source_btn.clicked.connect(lambda _checked=False, i=idx: self._pick_source(i))
            self.grid.addWidget(source_btn, row, 0)

            s_label = QLabel(f"S-{idx}")
            s_label.setFixedSize(MAPPER_PREVIEW_MAX_WIDTH, MAPPER_PREVIEW_MAX_HEIGHT)
            s_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            s_label.setStyleSheet("border: 1px solid #4a4a4a;")
            self.grid.addWidget(s_label, row, 1)
            self.source_labels[idx] = s_label

            x_label = QLabel("X")
            x_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.grid.addWidget(x_label, row, 2)

            target_btn = QPushButton(self._("Select target image"))
            target_btn.clicked.connect(lambda _checked=False, i=idx: self._pick_target(i))
            self.grid.addWidget(target_btn, row, 3)

            t_label = QLabel(f"T-{idx}")
            t_label.setFixedSize(MAPPER_PREVIEW_MAX_WIDTH, MAPPER_PREVIEW_MAX_HEIGHT)
            t_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            t_label.setStyleSheet("border: 1px solid #4a4a4a;")
            self.grid.addWidget(t_label, row, 4)
            self.target_labels[idx] = t_label

            if item.get("source", {}).get("cv2") is not None:
                s_label.setPixmap(
                    _numpy_bgr_to_pixmap(item["source"]["cv2"]).scaled(
                        MAPPER_PREVIEW_MAX_WIDTH,
                        MAPPER_PREVIEW_MAX_HEIGHT,
                        Qt.AspectRatioMode.KeepAspectRatio,
                        Qt.TransformationMode.SmoothTransformation,
                    )
                )

            if item.get("target", {}).get("cv2") is not None:
                t_label.setPixmap(
                    _numpy_bgr_to_pixmap(item["target"]["cv2"]).scaled(
                        MAPPER_PREVIEW_MAX_WIDTH,
                        MAPPER_PREVIEW_MAX_HEIGHT,
                        Qt.AspectRatioMode.KeepAspectRatio,
                        Qt.TransformationMode.SmoothTransformation,
                    )
                )

    def _pick_source(self, idx: int) -> None:
        source_path, _filter = QFileDialog.getOpenFileName(
            self,
            self._("select an source image"),
            RECENT_DIRECTORY_SOURCE or "",
            "Images (*.png *.jpg *.jpeg *.gif *.bmp)",
        )
        if not source_path:
            return

        cv2_img = cv2.imread(source_path)
        face = get_one_face(cv2_img)
        if not face:
            self.status.setText(self._("Face could not be detected in last upload!"))
            return

        x_min, y_min, x_max, y_max = face["bbox"]
        crop = cv2_img[int(y_min):int(y_max), int(x_min):int(x_max)]
        self.target_map[idx]["source"] = {"cv2": crop, "face": face}

        self.source_labels[idx].setPixmap(
            _numpy_bgr_to_pixmap(crop).scaled(
                MAPPER_PREVIEW_MAX_WIDTH,
                MAPPER_PREVIEW_MAX_HEIGHT,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )

    def _pick_target(self, idx: int) -> None:
        target_path, _filter = QFileDialog.getOpenFileName(
            self,
            self._("select an target image"),
            RECENT_DIRECTORY_TARGET or "",
            "Images (*.png *.jpg *.jpeg *.gif *.bmp)",
        )
        if not target_path:
            return

        cv2_img = cv2.imread(target_path)
        face = get_one_face(cv2_img)
        if not face:
            self.status.setText(self._("Face could not be detected in last upload!"))
            return

        x_min, y_min, x_max, y_max = face["bbox"]
        crop = cv2_img[int(y_min):int(y_max), int(x_min):int(x_max)]
        self.target_map[idx]["target"] = {"cv2": crop, "face": face}

        self.target_labels[idx].setPixmap(
            _numpy_bgr_to_pixmap(crop).scaled(
                MAPPER_PREVIEW_MAX_WIDTH,
                MAPPER_PREVIEW_MAX_HEIGHT,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )

    def _submit(self) -> None:
        if not has_valid_map():
            self.status.setText(self._("At least 1 source with target is required!"))
            return
        simplify_maps()
        self.accept()


class PreviewDialog(QDialog):
    def __init__(self, parent: QWidget, tr: Callable[[str], str], update_callback: Callable[[int], None]):
        super().__init__(parent)
        self._ = tr
        self._update_callback = update_callback

        self.setWindowTitle(self._("Preview"))
        self.resize(960, 600)

        layout = QVBoxLayout(self)
        self.image_label = QLabel()
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.valueChanged.connect(self._on_slider)
        self.slider.hide()

        layout.addWidget(self.image_label)
        layout.addWidget(self.slider)

    def _on_slider(self, value: int) -> None:
        self._update_callback(int(value))


class LivePreviewDialog(QDialog):
    def __init__(self, parent: QWidget, tr: Callable[[str], str]):
        super().__init__(parent)
        self._ = tr
        self.setWindowTitle(self._("Live Preview"))
        self.resize(PREVIEW_DEFAULT_WIDTH, PREVIEW_DEFAULT_HEIGHT)

        layout = QVBoxLayout(self)
        self.image_label = QLabel()
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.image_label)


class QtUIWindow(QMainWindow):
    def __init__(self, start: Callable[[], None], destroy: Callable[[], None], tr: Callable[[str], str]):
        super().__init__()
        self._ = tr
        self._start = start
        self._destroy = destroy

        self.settings = QSettings("DeepLiveCam", "DeepLiveCam")

        self.preview_dialog: PreviewDialog | None = None
        self.live_dialog: LivePreviewDialog | None = None

        self.cap = None
        self.capture_queue: queue.Queue | None = None
        self.processed_queue: queue.Queue | None = None
        self.stop_event: threading.Event | None = None
        self.cap_thread: threading.Thread | None = None
        self.proc_thread: threading.Thread | None = None
        self.live_timer: QTimer | None = None

        self.setWindowTitle(f"{modules.metadata.name} {modules.metadata.version} {modules.metadata.edition}")
        self.setMinimumSize(920, 860)

        self._build_ui()
        self._restore_last_source_path()

    def _build_ui(self) -> None:
        central = QWidget()
        root = QVBoxLayout(central)

        top_previews = QHBoxLayout()
        self.source_label = QLabel(self._("Source"))
        self.target_label = QLabel(self._("Target"))
        for lbl in (self.source_label, self.target_label):
            lbl.setFixedSize(240, 240)
            lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            lbl.setStyleSheet("border: 1px solid #3a3a3a; border-radius: 8px;")

        top_previews.addStretch(1)
        top_previews.addWidget(self.source_label)
        top_previews.addSpacing(36)
        top_previews.addWidget(self.target_label)
        top_previews.addStretch(1)

        top_buttons = QHBoxLayout()
        self.select_source_btn = QPushButton(self._("Select a face"))
        self.random_face_btn = QPushButton("🔄")
        self.swap_btn = QPushButton("↔")
        self.select_target_btn = QPushButton(self._("Select a target"))

        self.select_source_btn.clicked.connect(self.select_source_path)
        self.random_face_btn.clicked.connect(self.fetch_random_face)
        self.swap_btn.clicked.connect(self.swap_faces_paths)
        self.select_target_btn.clicked.connect(self.select_target_path)

        top_buttons.addWidget(self.select_source_btn)
        top_buttons.addWidget(self.random_face_btn)
        top_buttons.addWidget(self.swap_btn)
        top_buttons.addWidget(self.select_target_btn)

        options_group = QGroupBox(self._("Processing Options"))
        options_layout = QGridLayout(options_group)

        self.keep_fps = QCheckBox(self._("Keep fps"))
        self.keep_frames = QCheckBox(self._("Keep frames"))
        self.keep_audio = QCheckBox(self._("Keep audio"))
        self.many_faces = QCheckBox(self._("Many faces"))
        self.map_faces = QCheckBox(self._("Map faces"))
        self.poisson_blend = QCheckBox(self._("Poisson Blend"))
        self.show_fps = QCheckBox(self._("Show FPS"))
        self.color_correction = QCheckBox(self._("Fix Blueish Cam"))

        self.keep_fps.setChecked(modules.globals.keep_fps)
        self.keep_frames.setChecked(modules.globals.keep_frames)
        self.keep_audio.setChecked(modules.globals.keep_audio)
        self.many_faces.setChecked(modules.globals.many_faces)
        self.map_faces.setChecked(modules.globals.map_faces)
        self.poisson_blend.setChecked(modules.globals.poisson_blend)
        self.show_fps.setChecked(modules.globals.show_fps)
        self.color_correction.setChecked(modules.globals.color_correction)

        self.keep_fps.toggled.connect(lambda v: self._toggle_global("keep_fps", v))
        self.keep_frames.toggled.connect(lambda v: self._toggle_global("keep_frames", v))
        self.keep_audio.toggled.connect(lambda v: self._toggle_global("keep_audio", v))
        self.many_faces.toggled.connect(lambda v: self._toggle_global("many_faces", v))
        self.map_faces.toggled.connect(self._toggle_map_faces)
        self.poisson_blend.toggled.connect(lambda v: self._toggle_global("poisson_blend", v))
        self.show_fps.toggled.connect(lambda v: self._toggle_global("show_fps", v))
        self.color_correction.toggled.connect(lambda v: self._toggle_global("color_correction", v))

        options_layout.addWidget(self.keep_fps, 0, 0)
        options_layout.addWidget(self.keep_frames, 0, 1)
        options_layout.addWidget(self.keep_audio, 1, 0)
        options_layout.addWidget(self.many_faces, 1, 1)
        options_layout.addWidget(self.map_faces, 2, 0)
        options_layout.addWidget(self.poisson_blend, 2, 1)
        options_layout.addWidget(self.show_fps, 3, 0)
        options_layout.addWidget(self.color_correction, 3, 1)

        tuning_group = QGroupBox(self._("Enhancement and Mask"))
        tuning_layout = QFormLayout(tuning_group)

        self.enhancer_combo = QComboBox()
        self.enhancer_combo.addItems(["None", "GFPGAN", "GPEN-512", "GPEN-256"])
        self._set_initial_enhancer()
        self.enhancer_combo.currentTextChanged.connect(self._on_enhancer_change)

        self.opacity_slider = QSlider(Qt.Orientation.Horizontal)
        self.opacity_slider.setRange(0, 100)
        self.opacity_slider.setValue(int(modules.globals.opacity * 100))
        self.opacity_slider.valueChanged.connect(self._on_opacity_change)

        self.sharpness_slider = QSlider(Qt.Orientation.Horizontal)
        self.sharpness_slider.setRange(0, 50)
        self.sharpness_slider.setValue(int(modules.globals.sharpness * 10))
        self.sharpness_slider.valueChanged.connect(self._on_sharpness_change)

        self.mouth_slider = QSlider(Qt.Orientation.Horizontal)
        self.mouth_slider.setRange(0, 100)
        self.mouth_slider.setValue(int(modules.globals.mouth_mask_size))
        self.mouth_slider.sliderPressed.connect(self._on_mouth_press)
        self.mouth_slider.sliderReleased.connect(self._on_mouth_release)
        self.mouth_slider.valueChanged.connect(self._on_mouth_change)

        tuning_layout.addRow(QLabel("Face Enhancer"), self.enhancer_combo)
        tuning_layout.addRow(QLabel("Transparency"), self.opacity_slider)
        tuning_layout.addRow(QLabel("Sharpness"), self.sharpness_slider)
        tuning_layout.addRow(QLabel("Mouth Mask"), self.mouth_slider)

        camera_group = QGroupBox(self._("Live"))
        camera_layout = QHBoxLayout(camera_group)

        self.camera_combo = QComboBox()
        self.camera_indices, camera_names = get_available_cameras()
        if camera_names:
            self.camera_combo.addItems(camera_names)
        self.live_btn = QPushButton(self._("Live"))
        self.live_btn.setEnabled(bool(self.camera_indices))
        self.live_btn.clicked.connect(self.webcam_preview)

        camera_layout.addWidget(QLabel(self._("Select Camera:")))
        camera_layout.addWidget(self.camera_combo, 1)
        camera_layout.addWidget(self.live_btn)

        actions = QHBoxLayout()
        self.start_btn = QPushButton(self._("Start"))
        self.destroy_btn = QPushButton(self._("Destroy"))
        self.preview_btn = QPushButton(self._("Preview"))

        self.start_btn.clicked.connect(self.analyze_target)
        self.destroy_btn.clicked.connect(self._destroy)
        self.preview_btn.clicked.connect(self.toggle_preview)

        actions.addWidget(self.start_btn)
        actions.addWidget(self.destroy_btn)
        actions.addWidget(self.preview_btn)

        self.status_text = QLabel("")
        self.status_text.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.site_link = QLabel('<a href="https://deeplivecam.net">Deep Live Cam</a>')
        self.site_link.setOpenExternalLinks(True)
        self.site_link.setAlignment(Qt.AlignmentFlag.AlignCenter)

        root.addLayout(top_previews)
        root.addLayout(top_buttons)
        root.addWidget(options_group)
        root.addWidget(tuning_group)
        root.addWidget(camera_group)
        root.addLayout(actions)
        root.addWidget(self.status_text)
        root.addWidget(self.site_link)

        self.setCentralWidget(central)
        self.setStatusBar(QStatusBar())

    def closeEvent(self, event) -> None:
        self._stop_live_preview()
        self._destroy()
        event.accept()

    def _toggle_global(self, key: str, value: bool) -> None:
        setattr(modules.globals, key, value)
        save_switch_states()

    def _toggle_map_faces(self, value: bool) -> None:
        modules.globals.map_faces = value
        save_switch_states()

    def _set_initial_enhancer(self) -> None:
        if modules.globals.fp_ui.get("face_enhancer", False):
            self.enhancer_combo.setCurrentText("GFPGAN")
        elif modules.globals.fp_ui.get("face_enhancer_gpen512", False):
            self.enhancer_combo.setCurrentText("GPEN-512")
        elif modules.globals.fp_ui.get("face_enhancer_gpen256", False):
            self.enhancer_combo.setCurrentText("GPEN-256")
        else:
            self.enhancer_combo.setCurrentText("None")

    def _on_enhancer_change(self, choice: str) -> None:
        for key in ["face_enhancer", "face_enhancer_gpen256", "face_enhancer_gpen512"]:
            modules.globals.fp_ui[key] = False

        if choice == "GFPGAN":
            modules.globals.fp_ui["face_enhancer"] = True
        elif choice == "GPEN-512":
            modules.globals.fp_ui["face_enhancer_gpen512"] = True
        elif choice == "GPEN-256":
            modules.globals.fp_ui["face_enhancer_gpen256"] = True

        save_switch_states()

    def _on_opacity_change(self, value: int) -> None:
        modules.globals.opacity = value / 100.0
        if value == 0:
            modules.globals.face_swapper_enabled = False
            self.update_status("Transparency set to 0% - Face swapping disabled.")
        elif value == 100:
            modules.globals.face_swapper_enabled = True
            self.update_status("Transparency set to 100%.")
        else:
            modules.globals.face_swapper_enabled = True
            self.update_status(f"Transparency set to {value}%")

    def _on_sharpness_change(self, value: int) -> None:
        modules.globals.sharpness = value / 10.0
        self.update_status(f"Sharpness set to {modules.globals.sharpness:.1f}")

    def _on_mouth_change(self, value: int) -> None:
        modules.globals.mouth_mask_size = float(value)
        modules.globals.mouth_mask = value > 0
        if value == 0:
            modules.globals.show_mouth_mask_box = False
        save_switch_states()

    def _on_mouth_press(self) -> None:
        if modules.globals.mouth_mask_size > 0:
            modules.globals.show_mouth_mask_box = True

    def _on_mouth_release(self) -> None:
        modules.globals.show_mouth_mask_box = False

    def _restore_last_source_path(self) -> None:
        last_source = self.settings.value("ui/last_source_image", "", str)
        if last_source and os.path.exists(last_source) and is_image(last_source):
            modules.globals.source_path = last_source
            self.source_label.setPixmap(
                render_image_preview(last_source, (200, 200)).scaled(
                    self.source_label.width(),
                    self.source_label.height(),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )
            self.update_status(self._("Restored last source image"))

    def _save_last_source_path(self, source_path: str) -> None:
        self.settings.setValue("ui/last_source_image", source_path)

    def update_status(self, text: str) -> None:
        translated = _(text)
        self.status_text.setText(translated)
        self.statusBar().showMessage(translated)

    def fetch_random_face(self) -> None:
        try:
            response = requests.get(
                "https://thispersondoesnotexist.com/",
                headers={"User-Agent": "Mozilla/5.0"},
                timeout=10,
            )
            response.raise_for_status()
            temp_dir = tempfile.gettempdir()
            temp_path = os.path.join(temp_dir, "deep_live_cam_random_face.jpg")
            with open(temp_path, "wb") as f:
                f.write(response.content)
            modules.globals.source_path = temp_path
            self._save_last_source_path(temp_path)
            self.source_label.setPixmap(
                render_image_preview(temp_path, (200, 200)).scaled(
                    self.source_label.width(),
                    self.source_label.height(),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )
        except Exception as e:
            self.update_status(f"Failed to fetch random face: {e}")

    def select_source_path(self) -> None:
        global RECENT_DIRECTORY_SOURCE

        source_path, _filter = QFileDialog.getOpenFileName(
            self,
            self._("select an source image"),
            RECENT_DIRECTORY_SOURCE or "",
            "Images (*.png *.jpg *.jpeg *.gif *.bmp)",
        )
        if is_image(source_path):
            modules.globals.source_path = source_path
            RECENT_DIRECTORY_SOURCE = os.path.dirname(source_path)
            self._save_last_source_path(source_path)
            self.source_label.setPixmap(
                render_image_preview(source_path, (200, 200)).scaled(
                    self.source_label.width(),
                    self.source_label.height(),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )
        else:
            modules.globals.source_path = None
            self.source_label.clear()

    def swap_faces_paths(self) -> None:
        global RECENT_DIRECTORY_SOURCE, RECENT_DIRECTORY_TARGET

        source_path = modules.globals.source_path
        target_path = modules.globals.target_path

        if not is_image(source_path) or not is_image(target_path):
            return

        modules.globals.source_path = target_path
        modules.globals.target_path = source_path

        RECENT_DIRECTORY_SOURCE = os.path.dirname(modules.globals.source_path)
        RECENT_DIRECTORY_TARGET = os.path.dirname(modules.globals.target_path)

        self._save_last_source_path(modules.globals.source_path)

        self.source_label.setPixmap(
            render_image_preview(modules.globals.source_path, (200, 200)).scaled(
                self.source_label.width(),
                self.source_label.height(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )
        self.target_label.setPixmap(
            render_image_preview(modules.globals.target_path, (200, 200)).scaled(
                self.target_label.width(),
                self.target_label.height(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )

    def select_target_path(self) -> None:
        global RECENT_DIRECTORY_TARGET

        target_path, _filter = QFileDialog.getOpenFileName(
            self,
            self._("select an target image or video"),
            RECENT_DIRECTORY_TARGET or "",
            "Images and Videos (*.png *.jpg *.jpeg *.gif *.bmp *.mp4 *.mkv)",
        )
        if is_image(target_path):
            modules.globals.target_path = target_path
            RECENT_DIRECTORY_TARGET = os.path.dirname(target_path)
            self.target_label.setPixmap(
                render_image_preview(target_path, (200, 200)).scaled(
                    self.target_label.width(),
                    self.target_label.height(),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )
        elif is_video(target_path):
            modules.globals.target_path = target_path
            RECENT_DIRECTORY_TARGET = os.path.dirname(target_path)
            pix = render_video_preview(target_path, (200, 200))
            if pix is not None:
                self.target_label.setPixmap(
                    pix.scaled(
                        self.target_label.width(),
                        self.target_label.height(),
                        Qt.AspectRatioMode.KeepAspectRatio,
                        Qt.TransformationMode.SmoothTransformation,
                    )
                )
        else:
            modules.globals.target_path = None
            self.target_label.clear()

    def select_output_path(self) -> bool:
        global RECENT_DIRECTORY_OUTPUT

        if is_image(modules.globals.target_path):
            output_path, _filter = QFileDialog.getSaveFileName(
                self,
                self._("save image output file"),
                os.path.join(RECENT_DIRECTORY_OUTPUT or "", "output.png"),
                "Images (*.png *.jpg *.jpeg *.gif *.bmp)",
            )
        elif is_video(modules.globals.target_path):
            output_path, _filter = QFileDialog.getSaveFileName(
                self,
                self._("save video output file"),
                os.path.join(RECENT_DIRECTORY_OUTPUT or "", "output.mp4"),
                "Videos (*.mp4 *.mkv)",
            )
        else:
            output_path = ""

        if not output_path:
            return False

        modules.globals.output_path = output_path
        RECENT_DIRECTORY_OUTPUT = os.path.dirname(output_path)
        return True

    def analyze_target(self) -> None:
        if modules.globals.map_faces:
            modules.globals.source_target_map = []

            if is_image(modules.globals.target_path):
                self.update_status("Getting unique faces")
                get_unique_faces_from_target_image()
            elif is_video(modules.globals.target_path):
                self.update_status("Getting unique faces")
                get_unique_faces_from_target_video()

            if len(modules.globals.source_target_map) == 0:
                self.update_status("No faces found in target")
                return

            dialog = FaceMappingDialog(self, modules.globals.source_target_map, _)
            if dialog.exec() != QDialog.DialogCode.Accepted:
                return

        if self.select_output_path():
            self._start()

    def toggle_preview(self) -> None:
        if self.preview_dialog is not None and self.preview_dialog.isVisible():
            self.preview_dialog.hide()
            return

        if not modules.globals.source_path or not modules.globals.target_path:
            self.update_status("Please select source and target first")
            return

        if self.preview_dialog is None:
            self.preview_dialog = PreviewDialog(self, _, self.update_preview)

        if is_video(modules.globals.target_path):
            total = get_video_frame_total(modules.globals.target_path)
            self.preview_dialog.slider.setMaximum(max(total, 0))
            self.preview_dialog.slider.setValue(0)
            self.preview_dialog.slider.show()
        else:
            self.preview_dialog.slider.hide()

        self.update_preview(0)
        self.preview_dialog.show()

    def update_preview(self, frame_number: int = 0) -> None:
        if not modules.globals.source_path or not modules.globals.target_path:
            return

        self.update_status("Processing...")
        temp_frame = get_video_frame(modules.globals.target_path, frame_number)
        if temp_frame is None:
            return

        if modules.globals.nsfw_filter and check_and_ignore_nsfw(temp_frame):
            return

        source_face = get_one_face(cv2.imread(modules.globals.source_path))
        for frame_processor in get_frame_processors_modules(modules.globals.frame_processors):
            temp_frame = frame_processor.process_frame(source_face, temp_frame)

        pix = _numpy_bgr_to_pixmap(temp_frame).scaled(
            PREVIEW_MAX_WIDTH,
            PREVIEW_MAX_HEIGHT,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        if self.preview_dialog is not None:
            self.preview_dialog.image_label.setPixmap(pix)
        self.update_status("Processing succeed!")

    def webcam_preview(self) -> None:
        if modules.globals.map_faces:
            modules.globals.source_target_map = []
            add_blank_map()
            dialog = LiveMappingDialog(self, modules.globals.source_target_map, _)
            if dialog.exec() != QDialog.DialogCode.Accepted:
                return

        if modules.globals.source_path is None and not modules.globals.map_faces:
            self.update_status("Please select a source image first")
            return

        if not self.camera_indices:
            self.update_status("No camera available")
            return

        idx = self.camera_indices[self.camera_combo.currentIndex()]
        self._start_live_preview(idx)

    def _start_live_preview(self, camera_index: int) -> None:
        if self.live_dialog is None:
            self.live_dialog = LivePreviewDialog(self, _)
            self.live_dialog.finished.connect(lambda _r: self._stop_live_preview())

        self.cap = VideoCapturer(camera_index)
        if not self.cap.start(PREVIEW_DEFAULT_WIDTH, PREVIEW_DEFAULT_HEIGHT, 60):
            self.update_status("Failed to start camera")
            return

        self.capture_queue = queue.Queue(maxsize=2)
        self.processed_queue = queue.Queue(maxsize=2)
        self.stop_event = threading.Event()

        self.cap_thread = threading.Thread(
            target=_capture_thread_func,
            args=(self.cap, self.capture_queue, self.stop_event),
            daemon=True,
        )
        self.proc_thread = threading.Thread(
            target=_processing_thread_func,
            args=(self.capture_queue, self.processed_queue, self.stop_event),
            daemon=True,
        )

        self.cap_thread.start()
        self.proc_thread.start()

        self.live_timer = QTimer(self)
        self.live_timer.timeout.connect(self._pull_live_frame)
        self.live_timer.start(16)

        self.live_dialog.show()

    def _pull_live_frame(self) -> None:
        if self.stop_event is None or self.processed_queue is None or self.live_dialog is None:
            return

        if self.stop_event.is_set() or not self.live_dialog.isVisible():
            self._stop_live_preview()
            return

        try:
            frame = self.processed_queue.get_nowait()
        except queue.Empty:
            return

        if modules.globals.live_resizable:
            frame = fit_image_to_size(frame, self.live_dialog.width(), self.live_dialog.height())

        pix = _numpy_bgr_to_pixmap(frame).scaled(
            self.live_dialog.image_label.width() or PREVIEW_DEFAULT_WIDTH,
            self.live_dialog.image_label.height() or PREVIEW_DEFAULT_HEIGHT,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.live_dialog.image_label.setPixmap(pix)

    def _stop_live_preview(self) -> None:
        if self.live_timer is not None:
            self.live_timer.stop()
            self.live_timer.deleteLater()
            self.live_timer = None

        if self.stop_event is not None:
            self.stop_event.set()

        if self.cap_thread is not None:
            self.cap_thread.join(timeout=2.0)
            self.cap_thread = None

        if self.proc_thread is not None:
            self.proc_thread.join(timeout=2.0)
            self.proc_thread = None

        if self.cap is not None:
            self.cap.release()
            self.cap = None

        self.capture_queue = None
        self.processed_queue = None
        self.stop_event = None


def _capture_thread_func(cap, capture_queue: queue.Queue, stop_event: threading.Event) -> None:
    while not stop_event.is_set():
        ret, frame = cap.read()
        if not ret:
            stop_event.set()
            break
        try:
            capture_queue.put_nowait(frame)
        except queue.Full:
            try:
                capture_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                capture_queue.put_nowait(frame)
            except queue.Full:
                pass


def _processing_thread_func(
    capture_queue: queue.Queue,
    processed_queue: queue.Queue,
    stop_event: threading.Event,
) -> None:
    frame_processors = get_frame_processors_modules(modules.globals.frame_processors)
    source_image = None
    last_source_path = None
    prev_time = time.time()
    fps_update_interval = 0.5
    frame_count = 0
    fps = 0
    det_count = 0
    cached_target_face = None
    cached_many_faces = None

    while not stop_event.is_set():
        try:
            frame = capture_queue.get(timeout=0.05)
        except queue.Empty:
            continue

        temp_frame = frame

        if modules.globals.live_mirror:
            temp_frame = gpu_flip(temp_frame, 1)

        if not modules.globals.map_faces:
            if modules.globals.source_path and modules.globals.source_path != last_source_path:
                last_source_path = modules.globals.source_path
                source_image = get_one_face(cv2.imread(modules.globals.source_path))

            det_count += 1
            if det_count % 3 == 0:
                if modules.globals.many_faces:
                    cached_target_face = None
                    cached_many_faces = get_many_faces(temp_frame)
                else:
                    cached_target_face = get_one_face(temp_frame)
                    cached_many_faces = None

            for frame_processor in frame_processors:
                if frame_processor.NAME == "DLC.FACE-ENHANCER":
                    if modules.globals.fp_ui.get("face_enhancer", False):
                        temp_frame = frame_processor.process_frame(None, temp_frame)
                elif frame_processor.NAME == "DLC.FACE-ENHANCER-GPEN256":
                    if modules.globals.fp_ui.get("face_enhancer_gpen256", False):
                        temp_frame = frame_processor.process_frame(None, temp_frame)
                elif frame_processor.NAME == "DLC.FACE-ENHANCER-GPEN512":
                    if modules.globals.fp_ui.get("face_enhancer_gpen512", False):
                        temp_frame = frame_processor.process_frame(None, temp_frame)
                elif frame_processor.NAME == "DLC.FACE-SWAPPER":
                    swapped_bboxes = []
                    if modules.globals.many_faces and cached_many_faces:
                        result = temp_frame.copy()
                        for t_face in cached_many_faces:
                            result = frame_processor.swap_face(source_image, t_face, result)
                            if hasattr(t_face, "bbox") and t_face.bbox is not None:
                                swapped_bboxes.append(t_face.bbox.astype(int))
                        temp_frame = result
                    elif cached_target_face is not None:
                        temp_frame = frame_processor.swap_face(source_image, cached_target_face, temp_frame)
                        if hasattr(cached_target_face, "bbox") and cached_target_face.bbox is not None:
                            swapped_bboxes.append(cached_target_face.bbox.astype(int))
                    temp_frame = frame_processor.apply_post_processing(temp_frame, swapped_bboxes)
                else:
                    temp_frame = frame_processor.process_frame(source_image, temp_frame)
        else:
            modules.globals.target_path = None
            for frame_processor in frame_processors:
                if frame_processor.NAME == "DLC.FACE-ENHANCER":
                    if modules.globals.fp_ui.get("face_enhancer", False):
                        temp_frame = frame_processor.process_frame_v2(temp_frame)
                elif frame_processor.NAME in ("DLC.FACE-ENHANCER-GPEN256", "DLC.FACE-ENHANCER-GPEN512"):
                    fp_key = frame_processor.NAME.split(".")[-1].lower().replace("-", "_")
                    if modules.globals.fp_ui.get(fp_key, False):
                        temp_frame = frame_processor.process_frame_v2(temp_frame)
                else:
                    temp_frame = frame_processor.process_frame_v2(temp_frame)

        current_time = time.time()
        frame_count += 1
        if current_time - prev_time >= fps_update_interval:
            fps = frame_count / (current_time - prev_time)
            frame_count = 0
            prev_time = current_time

        if modules.globals.show_fps:
            cv2.putText(
                temp_frame,
                f"FPS: {fps:.1f}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2,
            )

        try:
            processed_queue.put_nowait(temp_frame)
        except queue.Full:
            try:
                processed_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                processed_queue.put_nowait(temp_frame)
            except queue.Full:
                pass


def get_available_cameras() -> tuple[list[int], list[str]]:
    if platform.system() == "Windows":
        try:
            graph = FilterGraph()
            devices = graph.get_input_devices()
            camera_indices = list(range(len(devices)))
            camera_names = devices
            if not camera_names:
                return [], ["No cameras found"]
            return camera_indices, camera_names
        except Exception:
            return [], ["No cameras found"]

    camera_indices = []
    camera_names = []

    if platform.system() == "Darwin":
        return [0, 1], ["Camera 0", "Camera 1"]

    video_devices = sorted(glob.glob("/dev/video*"))
    if not video_devices:
        return [], ["No cameras found (/dev/video* missing)"]

    for video_device in video_devices:
        try:
            idx = int(video_device.rsplit("video", 1)[1])
        except (IndexError, ValueError):
            continue

        cap = cv2.VideoCapture(idx, cv2.CAP_V4L2)
        if cap.isOpened():
            camera_indices.append(idx)
            camera_names.append(f"Camera {idx} ({video_device})")
        cap.release()

    if not camera_names:
        return [], ["No cameras found (detected devices, but none opened via V4L2)"]

    return camera_indices, camera_names


def update_status(text: str) -> None:
    if WINDOW is not None:
        WINDOW.update_status(text)


def check_and_ignore_nsfw(target, destroy: Callable | None = None) -> bool:
    from numpy import ndarray
    from modules.predicter import predict_frame, predict_image, predict_video

    if isinstance(target, str):
        check_nsfw = predict_image if has_image_extension(target) else predict_video
    elif isinstance(target, ndarray):
        check_nsfw = predict_frame
    else:
        return False

    if check_nsfw and check_nsfw(target):
        if destroy:
            destroy(to_quit=False)
        update_status("Processing ignored!")
        return True

    return False


def init(start: Callable[[], None], destroy: Callable[[], None], lang: str):
    global ROOT, WINDOW, _

    load_switch_states()

    if QApplication.instance() is None:
        ROOT = QApplication([])
    else:
        ROOT = QApplication.instance()

    lang_manager = LanguageManager(lang)
    _ = lang_manager._

    WINDOW = QtUIWindow(start, destroy, _)
    WINDOW.show()

    return QtMainloopAdapter(ROOT)
