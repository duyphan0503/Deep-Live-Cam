import time
from typing import Callable

import cv2
from PyQt6.QtCore import QTimer
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import QApplication, QLabel, QPushButton, QVBoxLayout, QWidget

import modules.globals
from modules.video_capture import VideoCapturer

_APP = None
_WINDOW = None
_STATUS_LABEL = None
_PREVIEW_LABEL = None
_TIMER = None
_CAP = None


def update_status(text: str) -> None:
    if _STATUS_LABEL is not None:
        _STATUS_LABEL.setText(text)


def _to_pixmap(frame):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    image = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888)
    return QPixmap.fromImage(image)


def _tick() -> None:
    global _CAP
    if _CAP is None:
        return
    ret, frame = _CAP.read()
    if not ret:
        return
    _PREVIEW_LABEL.setPixmap(_to_pixmap(frame))


def _start_live() -> None:
    global _CAP, _TIMER
    if _CAP is not None:
        return
    _CAP = VideoCapturer(0)
    if not _CAP.start(960, 540, 60):
        update_status("Failed to start camera")
        _CAP = None
        return
    _TIMER = QTimer()
    _TIMER.timeout.connect(_tick)
    _TIMER.start(16)
    update_status("Live preview started")


def _stop_live() -> None:
    global _CAP, _TIMER
    if _TIMER is not None:
        _TIMER.stop()
        _TIMER = None
    if _CAP is not None:
        _CAP.release()
        _CAP = None
    update_status("Live preview stopped")


def init(start: Callable[[], None], destroy: Callable[[], None], lang: str):
    global _APP, _WINDOW, _STATUS_LABEL, _PREVIEW_LABEL
    _APP = QApplication.instance() or QApplication([])

    window = QWidget()
    window.setWindowTitle("Deep Live Cam (PyQt6)")

    layout = QVBoxLayout()
    _PREVIEW_LABEL = QLabel("Live preview")
    _STATUS_LABEL = QLabel("Ready")

    btn_live = QPushButton("Live")
    btn_live.clicked.connect(_start_live)

    btn_start = QPushButton("Start Process")
    btn_start.clicked.connect(start)

    btn_stop = QPushButton("Destroy")
    btn_stop.clicked.connect(lambda: ( _stop_live(), destroy() ))

    layout.addWidget(_PREVIEW_LABEL)
    layout.addWidget(_STATUS_LABEL)
    layout.addWidget(btn_live)
    layout.addWidget(btn_start)
    layout.addWidget(btn_stop)
    window.setLayout(layout)

    _WINDOW = window
    return window


def run_event_loop(window) -> None:
    window.show()
    _APP.exec()
