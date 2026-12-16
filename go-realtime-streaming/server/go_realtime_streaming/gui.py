"""PySide6 window for selecting a clip, discovering a Go, and sending a stream."""

from __future__ import annotations

import argparse
import shutil
import sys
import threading
from pathlib import Path

import numpy as np
from PySide6.QtCore import QSettings, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QBrush, QColor, QDragEnterEvent, QDropEvent, QIcon, QImage, QPalette, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QScrollArea,
    QSlider,
    QStatusBar,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from go_realtime_streaming.audio import DEFAULT_VOLUME_DB
from go_realtime_streaming.pipeline import default_async_readback, inference_device
from go_realtime_streaming.depth import DEFAULT_DEPTH, DEFAULT_EASE
from go_realtime_streaming.discovery import discover
from go_realtime_streaming.hybrid import MODE_NAMES
from go_realtime_streaming.paths import DEFAULT_CHECKPOINT, MODEL_CHECKPOINTS, MODEL_LABELS, model_for_checkpoint, resolve_checkpoint
from go_realtime_streaming.protocol import TRANSMISSION_SIZES
from go_realtime_streaming.quality import JPEG_LIMIT, MAX_VIDEO_MBPS, MIN_VIDEO_MBPS, QUALITY_MAX, TARGET_VIDEO_MBPS
from go_realtime_streaming.stream import StreamError, StreamOptions, empty_stats, read_receiver_status, stream_clip
from go_realtime_streaming.video import DEFAULT_ZOOM, MAX_ZOOM, MIN_ZOOM, first_frame, fit_height_zoom, preview_frame, probe_video, window_travel

VIDEO_SUFFIXES = {".mp4", ".mov", ".mkv", ".avi", ".m4v"}
SEND_LABEL = "Send to Go"
STOP_LABEL = "Stop"
WAIT_LABEL = "Waiting..."
SETTINGS_ORG = "go-realtime-streaming"
SETTINGS_APP = "gui"

STAT_ROWS = (
    ("sender_fps", "Sender FPS", "{:.1f}"),
    ("painted_fps", "Painted FPS", "{:.1f}"),
    ("frames_sent", "Frames Sent", "{:d}"),
    ("frames_skipped", "Frames Skipped", "{:d}"),
    ("frames_dropped", "Frames Dropped", "{:d}"),
    ("jpeg_quality", "JPEG Quality", "{:d}"),
    ("jpeg_bytes_mean", "JPEG Size", "{:.1f} KB"),
    ("send_latency_ms", "Send Latency", "{:.1f} ms"),
    ("audio_packets", "Audio Packets", "{:d}"),
)
GPU_OFF = QColor("#f44747")

DARK_STYLE = """
QWidget {
    background: #1e1e1e;
    color: #d4d4d4;
    font-size: 13px;
}
QMainWindow, QStatusBar {
    background: #1e1e1e;
}
QLabel#sectionTitle {
    color: #9cdcfe;
    font-weight: 600;
    padding-top: 8px;
}
QLabel#hint {
    color: #858585;
}
QFrame#panel {
    background: #252526;
    border: 1px solid #3c3c3c;
    border-radius: 6px;
}
QComboBox, QLineEdit {
    background: #3c3c3c;
    border: 1px solid #3c3c3c;
    border-radius: 4px;
    padding: 4px 8px;
    color: #d4d4d4;
    selection-background-color: #264f78;
}
QComboBox:hover, QLineEdit:hover {
    border-color: #007acc;
}
QComboBox::drop-down {
    border: none;
    width: 22px;
}
QPushButton {
    background: #3c3c3c;
    border: 1px solid #3c3c3c;
    border-radius: 4px;
    padding: 6px 12px;
    color: #d4d4d4;
}
QPushButton:hover {
    background: #454545;
}
QPushButton:pressed {
    background: #2d2d30;
}
QPushButton:disabled {
    color: #6a6a6a;
    background: #2d2d30;
}
QPushButton#primary {
    background: #0e639c;
    border-color: #0e639c;
    color: #ffffff;
}
QPushButton#primary:hover {
    background: #1177bb;
}
QPushButton#primary:pressed {
    background: #0b4f7c;
}
QSlider::groove:horizontal {
    height: 4px;
    background: #3c3c3c;
    border-radius: 2px;
}
QSlider::sub-page:horizontal {
    background: #007acc;
    border-radius: 2px;
}
QSlider::handle:horizontal {
    width: 14px;
    height: 14px;
    margin: -6px 0;
    background: #1c97ea;
    border: 1px solid #007acc;
    border-radius: 7px;
}
QCheckBox::indicator {
    width: 14px;
    height: 14px;
    border: 1px solid #6a6a6a;
    border-radius: 3px;
    background: #3c3c3c;
}
QCheckBox::indicator:checked {
    background: #007acc;
    border-color: #007acc;
}
QTableWidget {
    background: #252526;
    alternate-background-color: #2a2d2e;
    border: 1px solid #3c3c3c;
    border-radius: 6px;
    gridline-color: #3c3c3c;
    selection-background-color: #264f78;
}
QHeaderView::section {
    background: #252526;
    color: #9cdcfe;
    border: none;
    border-bottom: 1px solid #3c3c3c;
    padding: 4px 8px;
}
QStatusBar {
    color: #858585;
    border-top: 1px solid #3c3c3c;
}
QLabel#preview {
    border: 1px solid #3c3c3c;
    border-radius: 6px;
    background: #1b1b1b;
    color: #858585;
}
"""


def rgb_pixmap(rgb: np.ndarray) -> QPixmap:
    """Convert an RGB array into a pixmap at the source size."""

    height, width = rgb.shape[:2]
    image = QImage(rgb.data, width, height, width * 3, QImage.Format.Format_RGB888).copy()
    return QPixmap.fromImage(image)


def missing_media_tools() -> list[str]:
    """Return ffmpeg tools that are not on PATH."""

    return [name for name in ("ffmpeg", "ffprobe") if shutil.which(name) is None]


def depth_accelerator() -> str:
    """Return the depth device label: CUDA, MPS, or Off."""

    kind = inference_device().type
    if kind == "cuda":
        return "CUDA"
    if kind == "mps":
        return "MPS"
    return "Off"


def apply_dark_theme(app: QApplication) -> None:
    """Use a dark blue editor palette close to Visual Studio Code."""

    app.setStyle("Fusion")
    palette = QPalette()
    text = QColor("#d4d4d4")
    palette.setColor(QPalette.ColorRole.Window, QColor("#252526"))
    palette.setColor(QPalette.ColorRole.WindowText, text)
    palette.setColor(QPalette.ColorRole.Base, QColor("#1e1e1e"))
    palette.setColor(QPalette.ColorRole.AlternateBase, QColor("#2a2d2e"))
    palette.setColor(QPalette.ColorRole.Text, text)
    palette.setColor(QPalette.ColorRole.Button, QColor("#3c3c3c"))
    palette.setColor(QPalette.ColorRole.ButtonText, text)
    palette.setColor(QPalette.ColorRole.Highlight, QColor("#264f78"))
    palette.setColor(QPalette.ColorRole.HighlightedText, QColor("#ffffff"))
    palette.setColor(QPalette.ColorRole.ToolTipBase, QColor("#252526"))
    palette.setColor(QPalette.ColorRole.ToolTipText, text)
    palette.setColor(QPalette.ColorRole.PlaceholderText, QColor("#858585"))
    app.setPalette(palette)
    app.setStyleSheet(DARK_STYLE)


class StreamWorker(QThread):
    """Run one stream on a background thread and emit status snapshots."""

    stats = Signal(dict)
    failed = Signal(str)
    finished_ok = Signal(dict)
    navigate = Signal(str)

    def __init__(self, options: StreamOptions, stop: threading.Event) -> None:
        super().__init__()
        self.options = options
        self.options.on_navigation = self.navigate.emit
        self.stop = stop

    def run(self) -> None:
        try:
            result = stream_clip(self.options, stop=self.stop, on_stats=self.stats.emit)
        except StreamError as exc:
            self.failed.emit(str(exc))
            return
        except Exception as exc:  # noqa: BLE001 - the window stays open after a stream error
            self.failed.emit(str(exc))
            return
        self.finished_ok.emit(result)


class DropPreview(QLabel):
    """Still preview that accepts a dropped video or calibration file."""

    video_dropped = Signal(str)
    calibration_dropped = Signal(str)
    clicked = Signal()

    def __init__(self) -> None:
        super().__init__("Drop or click to select a video")
        self.setObjectName("preview")
        self.setAcceptDrops(True)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(240, 320)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._source: QPixmap | None = None

    def set_frame(self, rgb: np.ndarray) -> None:
        """Keep the source frame and scale it to the current canvas."""

        self._source = rgb_pixmap(rgb)
        self._fit()

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt override
        super().resizeEvent(event)
        self._fit()

    def _fit(self) -> None:
        """Scale the stored frame to the canvas without changing its aspect."""

        if self._source is None or self._source.isNull():
            return
        target = self.size()
        if target.width() < 2 or target.height() < 2:
            return
        scaled = self._source.scaled(
            target,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        super().setPixmap(scaled)

    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt override
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()
        super().mousePressEvent(event)

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:  # noqa: N802 - Qt override
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent) -> None:  # noqa: N802 - Qt override
        for url in event.mimeData().urls():
            path = Path(url.toLocalFile())
            suffix = path.suffix.lower()
            if suffix == ".json":
                self.calibration_dropped.emit(str(path))
                return
            if suffix in VIDEO_SUFFIXES:
                self.video_dropped.emit(str(path))
                return


class StreamWindow(QMainWindow):
    """Main streaming window with a still preview, Go dropdown, and live controls."""

    def __init__(self, checkpoint: Path | None = None) -> None:
        super().__init__()
        self.setWindowTitle("Go Realtime Streamer")
        self.checkpoint_path = Path(checkpoint) if checkpoint is not None else DEFAULT_CHECKPOINT
        self.video_path: Path | None = None
        self.calibration_path: Path | None = None
        self.source_size = (0, 0)
        self.cast_size = (0, 0)
        self.zoom = DEFAULT_ZOOM
        self.preview_source: np.ndarray | None = None
        self.travel = 0
        self.worker: StreamWorker | None = None
        self._retired: list[StreamWorker] = []
        self.stop_event = threading.Event()
        self.last_stats = empty_stats()
        self.busy = True
        self.holding_status = False
        self.switch_after_stop = False
        self.settings = QSettings(SETTINGS_ORG, SETTINGS_APP)

        self.preview = DropPreview()
        self.preview.clicked.connect(self.choose_video)
        self.preview.video_dropped.connect(self.load_video)
        self.preview.calibration_dropped.connect(self.load_calibration)

        self.go_box = QComboBox()
        self.go_box.setEditable(True)
        self.go_box.setMinimumWidth(220)
        self.refresh_button = QPushButton("Discover")
        self.refresh_button.clicked.connect(self.refresh_devices)
        self.send_button = QPushButton(WAIT_LABEL)
        self.send_button.setObjectName("primary")
        self.send_button.setEnabled(False)
        self.send_button.clicked.connect(self.toggle_send)

        self.calibration_name = QLabel("Placeholder calibration")
        self.calibration_name.setObjectName("hint")
        self.calibration_button = QPushButton("Choose file")
        self.calibration_button.clicked.connect(self.choose_calibration)
        self.calibration_clear = QPushButton("Clear")
        self.calibration_clear.clicked.connect(self.clear_calibration)
        self.calibration_clear.setEnabled(False)

        self.model_box = QComboBox()
        self._fill_models()
        self.model_box.currentIndexChanged.connect(self._model_changed)

        self.offset_slider = QSlider(Qt.Orientation.Horizontal)
        self.offset_slider.setRange(0, 0)
        self.offset_slider.setEnabled(False)
        self.offset_slider.setToolTip("Zoom in or fit a wide video to height to pan horizontally.")
        self.offset_value = QLabel("Center")
        self.offset_value.setMinimumWidth(72)
        self.offset_slider.valueChanged.connect(self._offset_changed)

        self.zoom_slider = QSlider(Qt.Orientation.Horizontal)
        self.zoom_slider.setRange(int(MIN_ZOOM * 100), int(MAX_ZOOM * 100))
        self.zoom_slider.setValue(round(DEFAULT_ZOOM * 100))
        self.zoom_value = QLabel(f"{DEFAULT_ZOOM:.2f}")
        self.zoom_value.setMinimumWidth(72)
        self.zoom_slider.valueChanged.connect(self._zoom_changed)

        self.auto_focus = QCheckBox("Auto Focus")
        self.auto_focus.setChecked(True)
        self.focus_slider = QSlider(Qt.Orientation.Horizontal)
        self.focus_slider.setRange(0, 100)
        self.focus_slider.setValue(35)
        self.focus_slider.setEnabled(False)
        self.focus_value = QLabel("Auto")
        self.focus_value.setMinimumWidth(72)
        self.auto_focus.toggled.connect(self._focus_mode)
        self.focus_slider.valueChanged.connect(self._focus_changed)

        self.depth_slider = QSlider(Qt.Orientation.Horizontal)
        self.depth_slider.setRange(0, 200)
        self.depth_slider.setValue(int(DEFAULT_DEPTH))
        self.depth_value = QLabel(str(int(DEFAULT_DEPTH)))
        self.depth_value.setMinimumWidth(72)
        self.depth_slider.valueChanged.connect(self._depth_changed)

        self.ease_slider = QSlider(Qt.Orientation.Horizontal)
        self.ease_slider.setRange(0, 100)
        self.ease_slider.setValue(int(DEFAULT_EASE))
        self.ease_value = QLabel(f"{int(DEFAULT_EASE)}%")
        self.ease_value.setMinimumWidth(72)
        self.ease_slider.valueChanged.connect(self._ease_changed)

        self.volume_slider = QSlider(Qt.Orientation.Horizontal)
        self.volume_slider.setRange(-48, 0)
        self.volume_slider.setValue(int(DEFAULT_VOLUME_DB))
        self.volume_value = QLabel(f"{int(DEFAULT_VOLUME_DB)} dB")
        self.volume_value.setMinimumWidth(72)
        self.volume_slider.valueChanged.connect(self._volume_changed)

        self.quality_slider = QSlider(Qt.Orientation.Horizontal)
        self.quality_slider.setRange(0, QUALITY_MAX)
        self.quality_slider.setValue(0)
        self.quality_value = QLabel("Auto")
        self.quality_value.setMinimumWidth(72)
        self.quality_slider.valueChanged.connect(self._quality_changed)

        self.max_quality_slider = QSlider(Qt.Orientation.Horizontal)
        self.max_quality_slider.setRange(1, JPEG_LIMIT)
        self.max_quality_slider.setValue(QUALITY_MAX)
        self.max_quality_value = QLabel(str(QUALITY_MAX))
        self.max_quality_value.setMinimumWidth(72)
        self.max_quality_slider.setToolTip("Allow higher quality when bandwidth permits. Match the minimum to lock quality.")
        self.max_quality_slider.valueChanged.connect(self._max_quality_changed)

        self.bandwidth_slider = QSlider(Qt.Orientation.Horizontal)
        self.bandwidth_slider.setRange(round(MIN_VIDEO_MBPS * 10), round(MAX_VIDEO_MBPS * 10))
        self.bandwidth_slider.setValue(round(TARGET_VIDEO_MBPS * 10))
        self.bandwidth_slider.setPageStep(50)
        self.bandwidth_value = QLabel(f"{TARGET_VIDEO_MBPS:.1f} Mbps")
        self.bandwidth_value.setMinimumWidth(90)
        self.bandwidth_slider.setToolTip(
            "Adaptive video target. Audio is separate. A high minimum JPEG quality can exceed this target."
        )
        self.bandwidth_slider.valueChanged.connect(self._bandwidth_changed)

        self.source_slider = QSlider(Qt.Orientation.Horizontal)
        self.source_slider.setRange(50, 100)
        self.source_slider.setValue(100)
        self.source_slider.setToolTip("Resize each view before weaving. Depth estimation stays at full resolution.")
        self.source_value = QLabel("100%")
        self.source_value.setMinimumWidth(72)
        self.transmission_steps = tuple(TRANSMISSION_SIZES)
        self.transmission_slider = QSlider(Qt.Orientation.Horizontal)
        self.transmission_slider.setRange(0, len(self.transmission_steps) - 1)
        self.transmission_slider.setPageStep(1)
        self.transmission_slider.setValue(len(self.transmission_steps) - 1)
        self.transmission_value = QLabel()
        self.transmission_value.setMinimumWidth(140)
        self.transmission_slider.setToolTip(
            "Experimental. Smaller JPEGs can soften the 3D effect or cause ghosting. Return to 100% to restore it."
        )
        self.source_slider.valueChanged.connect(self._resolution_changed)
        self.transmission_slider.valueChanged.connect(self._resolution_changed)
        self._resolution_changed()

        self.jpeg_mode = QComboBox()
        self.jpeg_mode.addItem("Standard JPEG", "standard")
        self.jpeg_mode.addItem("Standard JPEG, aligned", "aligned")
        self.jpeg_mode.addItem("Custom tables only", "tables")
        self.jpeg_mode.addItem("Lenticular JPEG (experimental)", "lenticular")
        self.jpeg_mode.addItem("Hybrid (experimental)", "hybrid")
        self.jpeg_mode.currentIndexChanged.connect(self._encoding_changed)
        self.jpeg_mode.setToolTip(
            "Choose before starting. Aligned modes need the updated listener and a real calibration. "
            "Hybrid needs the rebuilt painter and sends full frames to an older listener."
        )
        self.async_box = QCheckBox("Async GPU readback")
        self.async_box.setChecked(default_async_readback())
        self.async_box.setToolTip("Overlap transfers using two GPU buffers. Adds one frame of video delay.")
        self.cast_server = None
        self.cast_timer = QTimer(self)
        self.cast_timer.setInterval(75)
        self.cast_timer.timeout.connect(self._accept_cast)
        self.cast_box = QCheckBox("Browser Cast")
        self.cast_box.toggled.connect(self._cast_mode_changed)
        self.loop_box = QCheckBox("Loop")
        self.loop_box.setChecked(True)
        self.loop_box.toggled.connect(self._loop_changed)

        self.accelerator = depth_accelerator()
        self.stats_table = QTableWidget(len(STAT_ROWS) + 1, 2)
        self.stats_table.setHorizontalHeaderLabels(["", ""])
        self.stats_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.stats_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.stats_table.horizontalHeader().hide()
        self.stats_table.verticalHeader().hide()
        self.stats_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.stats_table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.stats_table.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.stats_table.setAlternatingRowColors(True)
        self.stats_table.setShowGrid(False)
        row_height = max(22, self.stats_table.fontMetrics().height() + 4)
        self.stats_table.verticalHeader().setMinimumSectionSize(row_height)
        self.stats_table.verticalHeader().setDefaultSectionSize(row_height)
        self.stats_table.setFixedHeight(row_height * (len(STAT_ROWS) + 1) + 8)
        self.stage_stats = QLabel()
        self._fill_stats(self.last_stats)

        top = QHBoxLayout()
        top.addWidget(QLabel("Go"))
        top.addWidget(self.go_box, 1)
        top.addWidget(self.refresh_button)
        top.addWidget(self.send_button)

        calibration = QFrame()
        calibration.setObjectName("panel")
        calibration_layout = QVBoxLayout(calibration)
        calibration_title = QLabel("Calibration")
        calibration_title.setObjectName("sectionTitle")
        calibration_buttons = QHBoxLayout()
        calibration_buttons.addWidget(self.calibration_button)
        calibration_buttons.addWidget(self.calibration_clear)
        calibration_buttons.addStretch(1)
        calibration_layout.addWidget(calibration_title)
        calibration_layout.addWidget(self.calibration_name)
        calibration_layout.addLayout(calibration_buttons)
        model_row = QHBoxLayout()
        model_row.addWidget(QLabel("Model"))
        model_row.addWidget(self.model_box, 1)
        calibration_layout.addLayout(model_row)

        live = QFormLayout()
        zoom_row = self._row(self.zoom_slider, self.zoom_value)
        self.fit_height_button = QPushButton("Fit to height")
        self.fit_height_button.setToolTip("Fit the full video height. Wide videos will be cropped at the sides.")
        self.fit_height_button.setEnabled(False)
        self.fit_height_button.clicked.connect(self._fit_height)
        zoom_row.layout().addWidget(self.fit_height_button)
        live.addRow("Zoom", zoom_row)
        offset_row = self._row(self.offset_slider, self.offset_value)
        self.center_button = QPushButton("Center")
        self.center_button.setMinimumWidth(self.fit_height_button.sizeHint().width())
        self.center_button.setToolTip("Center the video horizontally without changing zoom.")
        self.center_button.setEnabled(False)
        self.center_button.clicked.connect(lambda: self.offset_slider.setValue(self.travel // 2))
        offset_row.layout().addWidget(self.center_button)
        live.addRow("X Position", offset_row)
        live.addRow(self.auto_focus, self._row(self.focus_slider, self.focus_value))
        live.addRow("Depth", self._row(self.depth_slider, self.depth_value))
        live.addRow("Depth Ease", self._row(self.ease_slider, self.ease_value))
        live.addRow("Volume", self._row(self.volume_slider, self.volume_value))
        live.addRow("Encoding", self.jpeg_mode)
        live.addRow("Min JPEG Quality", self._row(self.quality_slider, self.quality_value))
        live.addRow("Max JPEG Quality", self._row(self.max_quality_slider, self.max_quality_value))
        live.addRow("Max Video Bandwidth", self._row(self.bandwidth_slider, self.bandwidth_value))
        live.addRow("Source Resolution", self._row(self.source_slider, self.source_value))
        live.addRow("Transmission Resolution", self._row(self.transmission_slider, self.transmission_value))
        live.addRow(self.loop_box, self.async_box)

        right = QVBoxLayout()
        right.addLayout(top)
        right.addWidget(calibration)
        right.addWidget(self.cast_box)
        right.addWidget(self._section("Live"))
        right.addLayout(live)
        right.addWidget(self._section("Stream"))
        right.addWidget(self.stats_table)
        right.addWidget(self.stage_stats)
        right.addStretch(1)

        body = QHBoxLayout()
        body.setContentsMargins(12, 12, 12, 12)
        body.setSpacing(12)
        body.addWidget(self.preview, 1)
        controls = QWidget()
        right.setContentsMargins(0, 0, 0, 0)
        controls.setLayout(right)
        scroll = QScrollArea()
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidgetResizable(True)
        scroll.setWidget(controls)
        scroll.setMinimumWidth(controls.minimumSizeHint().width() + scroll.verticalScrollBar().sizeHint().width())
        body.addWidget(scroll, 1)

        root = QWidget()
        root.setLayout(body)
        self.setCentralWidget(root)

        self.status = QStatusBar()
        self.setStatusBar(self.status)
        self.status.showMessage("Waiting...")
        self.resize(1100, 930)
        self.hold_timer = QTimer(self)
        self.hold_timer.setInterval(500)
        self.hold_timer.timeout.connect(self._poll_hold)
        self.hold_timer.start()
        QTimer.singleShot(0, self.refresh_devices)

    def _section(self, title: str) -> QLabel:
        label = QLabel(title)
        label.setObjectName("sectionTitle")
        return label

    def _row(self, slider: QSlider, label: QLabel) -> QWidget:
        box = QWidget()
        layout = QHBoxLayout(box)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(slider, 1)
        layout.addWidget(label)
        return box

    def _fill_stats(self, stats: dict) -> None:
        receiver = ""
        if "decoded_fps" in stats:
            receiver = (
                f"\nGo  In {stats['received_fps']:.1f} fps    Decoded {stats['decoded_fps']:.1f} fps    "
                f"Pending {stats['pending']}    Late {stats['late_frames']}"
                f"\nDecode {stats['decode_ms']:.1f} ms    Paint {stats['paint_ms']:.1f} ms    "
                f"Received - painted {stats['paint_gap']}"
            )
        if stats.get("jpeg_mode") in ("aligned", "lenticular"):
            blue, red = stats.get("row_offsets", (0, 0))
            if blue or red:
                receiver += f"\nAlignment rows    Blue {blue:+d}    Red {red:+d}"
            elif stats.get("jpeg_mode") == "lenticular":
                receiver += "\nNo alignment shift for this calibration. Using custom tables only."
            else:
                receiver += "\nNo alignment shift for this calibration. Using standard JPEG."
        if stats.get("jpeg_mode") == "hybrid":
            mode = int(stats.get("hybrid_mode") or 0)
            receiver += f"\nHybrid {MODE_NAMES[mode]}    Changed tiles {int(stats.get('changed_tiles') or 0)}"
        self.stage_stats.setText(
            f"Read wait {stats.get('read_ms', 0):.1f} ms    Crop {stats.get('crop_ms', 0):.1f} ms    "
            f"Depth {stats.get('depth_ms', 0):.1f} ms    Views {stats.get('views_ms', 0):.1f} ms\n"
            f"Weave {stats.get('weave_ms', 0):.1f} ms    JPEG {stats.get('jpeg_ms', 0):.1f} ms    "
            f"Queues  JPEG {stats.get('encode_queue', 0)}/2    Send {stats.get('send_queue', 0)}/2"
            f"\nVideo Mbps    Sent {stats.get('video_sent_mbps', 0):.1f}    "
            f"Need at 24 FPS {stats.get('video_demand_mbps', 0):.1f}    "
            f"Budget {stats.get('video_budget_mbps', self.bandwidth_slider.value() / 10):.1f}{receiver}"
        )
        for row, (key, label, template) in enumerate(STAT_ROWS):
            raw = stats.get(key) or 0
            if key == "jpeg_bytes_mean":
                text = template.format(float(raw) / 1024.0)
            elif key in {"frames_sent", "frames_skipped", "frames_dropped", "jpeg_quality", "audio_packets"}:
                text = template.format(int(raw))
            else:
                text = template.format(float(raw))
            name_item = QTableWidgetItem(label)
            value_item = QTableWidgetItem(text)
            value_item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            self.stats_table.setItem(row, 0, name_item)
            self.stats_table.setItem(row, 1, value_item)
        gpu_label = QTableWidgetItem("GPU")
        gpu_value = QTableWidgetItem(self.accelerator)
        gpu_value.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        if self.accelerator == "Off":
            brush = QBrush(GPU_OFF)
            gpu_label.setForeground(brush)
            gpu_value.setForeground(brush)
        self.stats_table.setItem(len(STAT_ROWS), 0, gpu_label)
        self.stats_table.setItem(len(STAT_ROWS), 1, gpu_value)

    def _offset_changed(self, value: int) -> None:
        centered = self.travel == 0 or value == self.travel // 2
        self.center_button.setEnabled(not centered)
        self.offset_value.setText("Center" if centered else str(value))
        self._refresh_preview()
        self._push_live()

    def _refresh_preview(self) -> None:
        """Show the cropped portrait region for the current zoom and X position."""

        if self.cast_server or self.preview_source is None:
            return
        framed = preview_frame(
            self.preview_source,
            self.offset_slider.value(),
            self.zoom,
        )
        self.preview.set_frame(framed)

    def _zoom_changed(self, value: int) -> None:
        self.zoom = value / 100.0
        self.zoom_value.setText(f"{self.zoom:.2f}")
        self._place_offset(self.zoom)

    def _active_size(self) -> tuple[int, int]:
        return self.cast_size if self.cast_server else self.source_size

    def _center_fraction(self) -> float:
        width, _height = self._active_size()
        if width <= 0 or self.travel <= 0:
            return 0.5
        crop_w = max(1, width - self.travel)
        return (self.offset_slider.value() + crop_w / 2.0) / width

    def _place_offset(self, zoom: float, center_frac: float | None = None) -> None:
        width, height = self._active_size()
        if center_frac is None:
            center_frac = self._center_fraction()
        self.travel = window_travel(width, height, zoom) if width and height else 0
        self.offset_slider.setEnabled(self.travel > 0)
        crop_w = max(1, width - self.travel)
        left = self.travel // 2 if center_frac == 0.5 else round(center_frac * width - crop_w / 2.0)
        left = max(0, min(self.travel, left))
        self.offset_slider.blockSignals(True)
        self.offset_slider.setRange(0, self.travel)
        self.offset_slider.setValue(left)
        self.offset_slider.blockSignals(False)
        self._offset_changed(left)

    def _fit_height(self) -> None:
        self._set_zoom(fit_height_zoom(*self._active_size()))
        self._place_offset(self.zoom)

    def _set_zoom(self, zoom: float) -> None:
        # Keep the exact ratio for rendering, even though the slider shows hundredths.
        self.zoom = max(MIN_ZOOM, zoom)
        value = int(round(max(MIN_ZOOM, zoom) * 100))
        self.zoom_slider.blockSignals(True)
        if value > self.zoom_slider.maximum():
            self.zoom_slider.setMaximum(value)
        self.zoom_slider.setValue(value)
        self.zoom_slider.blockSignals(False)
        self.zoom_value.setText(f"{self.zoom:.2f}")

    def _focus_mode(self, checked: bool) -> None:
        self.focus_slider.setEnabled(not checked)
        self.focus_value.setText("Auto" if checked else f"{self.focus_slider.value() / 100.0:.2f}")
        self._push_live()

    def _focus_changed(self, value: int) -> None:
        if not self.auto_focus.isChecked():
            self.focus_value.setText(f"{value / 100.0:.2f}")
        self._push_live()

    def _depth_changed(self, value: int) -> None:
        self.depth_value.setText(str(value))
        self._push_live()

    def _ease_changed(self, value: int) -> None:
        self.ease_value.setText(f"{value}%")
        self._push_live()

    def _volume_changed(self, value: int) -> None:
        self.volume_value.setText(f"{value} dB")
        self._push_live()

    def _quality_changed(self, value: int) -> None:
        auto = "Auto" if self.jpeg_mode.currentData() in ("standard", "aligned", "hybrid") else "Auto (1)"
        self.quality_value.setText(auto if value <= 0 else str(value))
        self._push_live()

    def _max_quality_changed(self, value: int) -> None:
        self.max_quality_value.setText(str(value))
        self.quality_slider.setMaximum(value)
        self._push_live()

    def _encoding_changed(self) -> None:
        aligned = self.jpeg_mode.currentData() in ("aligned", "lenticular", "hybrid")
        if aligned:
            self.transmission_slider.setValue(len(self.transmission_steps) - 1)
        self.transmission_slider.setEnabled(not aligned)
        self._quality_changed(self.quality_slider.value())

    def _resolution_changed(self) -> None:
        self.source_value.setText(f"{self.source_slider.value()}%")
        percent = self.transmission_steps[self.transmission_slider.value()]
        width, height = TRANSMISSION_SIZES[percent]
        self.transmission_value.setText(f"{percent}%  {width} x {height}")
        self._push_live()

    def _bandwidth_changed(self, value: int) -> None:
        self.bandwidth_value.setText(f"{value / 10:.1f} Mbps")
        self._push_live()
        self._fill_stats(self.last_stats)

    def _quality_floor(self) -> int | None:
        value = int(self.quality_slider.value())
        return None if value <= 0 else value

    def _loop_changed(self, _checked: bool) -> None:
        self._push_live()

    def _push_live(self) -> None:
        """Copy live controls onto a stream that is already running."""

        if self.worker is None or not self.worker.isRunning():
            return
        focus = None if self.auto_focus.isChecked() else self.focus_slider.value() / 100.0
        self.worker.options.set_live(
            focus=focus,
            zoom=self.zoom,
            depth=float(self.depth_slider.value()),
            ease=float(self.ease_slider.value()),
            volume_db=float(self.volume_slider.value()),
            loop=self.loop_box.isChecked(),
            focus_set=True,
            min_jpeg_quality=self._quality_floor(),
            max_jpeg_quality=self.max_quality_slider.value(),
            video_mbps=self.bandwidth_slider.value() / 10,
            source_percent=self.source_slider.value(),
            transmission_percent=self.transmission_steps[self.transmission_slider.value()],
            quality_set=True,
            offset_x=self.offset_slider.value(),
            offset_set=True,
        )

    def show_error(self, message: str) -> None:
        """Show an error in the status bar and keep the last statistics."""

        self.status.showMessage(message)

    def _stream_running(self) -> bool:
        return self.worker is not None and self.worker.isRunning()

    def _cast_mode_changed(self, enabled):
        if enabled:
            try:
                from .cast import BrowserCast
                self.cast_server = BrowserCast()
            except (ImportError, OSError) as exc:
                self.cast_box.setChecked(False)
                self.show_error(f"Cannot start Browser Cast: {exc}")
                return
            self.cast_timer.start()
            self.status.showMessage("Ready to cast from Chrome or Edge")
        else:
            self.cast_timer.stop()
            if self.cast_server:
                self.cast_server.close()
                self.cast_server = None
            self.status.showMessage("Ready")
        self.cast_size = (0, 0)
        self.fit_height_button.setEnabled(not enabled and self.video_path is not None)
        self.loop_box.setEnabled(not enabled)
        self._place_offset(self.zoom, center_frac=0.5)
        self._sync_send_button()

    def _accept_cast(self):
        if self.busy or self.worker is not None or not self.cast_server:
            return
        session = self.cast_server.claim()
        if session:
            self.toggle_send(session=session)

    def _sync_send_button(self) -> None:
        """Show Waiting while the window cannot start a send."""

        if self.busy or (self._stream_running() and self.stop_event.is_set()):
            self.send_button.setText(WAIT_LABEL)
            self.send_button.setEnabled(False)
            return
        if self._stream_running():
            self.send_button.setText(STOP_LABEL)
            self.send_button.setEnabled(True)
            return
        self.send_button.setText("Cast ready" if self.cast_server else SEND_LABEL)
        self.send_button.setEnabled(self.cast_server is None)

    def _poll_hold(self) -> None:
        """Show the Go hold countdown while the panel is still reserved."""

        if self.cast_server or self.busy or self._stream_running():
            return
        host = self.selected_host()
        if not host:
            return
        status = read_receiver_status(host, timeout=0.15)
        if status.get("holding"):
            remaining = max(0, int(float(status.get("hold_remaining_s") or 0) + 0.999))
            self.holding_status = True
            self.status.showMessage(f"Holding the Go for {remaining}s")
            return
        if self.holding_status:
            self.holding_status = False
            self.status.showMessage("Ready")

    def refresh_devices(self) -> None:
        """Fill the Go dropdown from UDP discovery replies."""

        self.busy = True
        self._sync_send_button()
        self.status.showMessage("Waiting...")
        current = self.go_box.currentText().strip()
        self.go_box.clear()
        try:
            found = discover()
        except OSError as exc:
            self.show_error(f"Discovery failed: {exc}")
            if current:
                self.go_box.addItem(current)
            self._finish_refresh()
            return
        if not found:
            self.show_error("Discovery found no Looking Glass Go.")
            if current:
                self.go_box.addItem(current)
            self._finish_refresh()
            return
        for item in found:
            self.go_box.addItem(item.label, item.host)
        self.status.showMessage("Ready")
        self._finish_refresh()

    def _finish_refresh(self) -> None:
        """Leave discovery and load the remembered clip after the button is ready."""

        self.busy = False
        self._sync_send_button()
        if self.video_path is None:
            QTimer.singleShot(0, self._restore_files)

    def _saved_path(self, key: str) -> Path | None:
        text = str(self.settings.value(key) or "").strip()
        if not text:
            return None
        path = Path(text)
        return path if path.is_file() else None

    def _restore_files(self) -> None:
        """Reload the last video and calibration file when those files still exist."""

        calibration = self._saved_path("calibration")
        if calibration is not None:
            self.load_calibration(str(calibration))
        video = self._saved_path("video")
        if video is not None:
            self.load_video(str(video))

    def _dialog_dir(self, path: Path | None) -> str:
        if path is not None and path.parent.is_dir():
            return str(path.parent)
        return ""

    def choose_video(self) -> None:
        """Open a file picker for the source clip."""

        path, _filter = QFileDialog.getOpenFileName(
            self,
            "Select video",
            self._dialog_dir(self.video_path or self._saved_path("video")),
            "Video (*.mp4 *.mov *.mkv *.avi *.m4v)",
        )
        if path:
            self.load_video(path)

    def load_video(self, path: str) -> None:
        """Load a still preview of the first frame and reset the X slider."""

        video = Path(path)
        streaming = self._stream_running()
        try:
            info = probe_video(video)
            frame = first_frame(video)
        except Exception as exc:  # noqa: BLE001 - keep the window open after a preview error
            self.show_error(str(exc))
            return
        self.video_path = video
        width = int(info["width"])
        height = int(info["height"])
        self.source_size = (width, height)
        self.fit_height_button.setEnabled(self.cast_server is None)
        self._set_zoom(DEFAULT_ZOOM)
        self.preview_source = frame
        self._place_offset(self.zoom, center_frac=0.5)
        self._refresh_preview()
        self.settings.setValue("video", str(video))
        self.status.showMessage(video.name)
        if self.cast_server:
            return
        if streaming or self.switch_after_stop:
            self.switch_after_stop = True
            if streaming and not self.stop_event.is_set():
                self.stop_event.set()
                self.busy = True
                self._sync_send_button()
            self.status.showMessage(f"Switching to {video.name}")

    def choose_calibration(self) -> None:
        """Open a file picker for a Go visual.json."""

        path, _filter = QFileDialog.getOpenFileName(
            self,
            "Select calibration",
            self._dialog_dir(self.calibration_path or self._saved_path("calibration")),
            "JSON (*.json)",
        )
        if path:
            self.load_calibration(path)

    def load_calibration(self, path: str) -> None:
        """Remember a dropped or selected calibration file."""

        self.calibration_path = Path(path)
        self.calibration_name.setText(self.calibration_path.name)
        self.calibration_clear.setEnabled(True)
        self.settings.setValue("calibration", str(self.calibration_path))

    def clear_calibration(self) -> None:
        """Return to the built-in placeholder calibration."""

        self.calibration_path = None
        self.calibration_name.setText("Placeholder calibration")
        self.calibration_clear.setEnabled(False)
        self.settings.remove("calibration")

    def _fill_models(self) -> None:
        """List the released checkpoints, plus a custom file passed at launch."""

        self.model_box.blockSignals(True)
        self.model_box.clear()
        for name, path in MODEL_CHECKPOINTS.items():
            if path.is_file():
                self.model_box.addItem(MODEL_LABELS[name], str(path))
        selected = str(self.checkpoint_path)
        index = self.model_box.findData(selected)
        if index < 0:
            self.model_box.addItem(self.checkpoint_path.name, selected)
            index = self.model_box.count() - 1
        self.model_box.setCurrentIndex(max(index, 0))
        self.model_box.blockSignals(False)
        self.checkpoint_path = Path(str(self.model_box.currentData() or self.checkpoint_path))

    def _model_changed(self, _index: int) -> None:
        """Remember the checkpoint that the next send should load."""

        data = self.model_box.currentData()
        if not data:
            return
        self.checkpoint_path = Path(str(data))
        name = model_for_checkpoint(self.checkpoint_path)
        if name:
            self.settings.setValue("model", name)
        else:
            self.settings.setValue("checkpoint", str(self.checkpoint_path))

    def selected_checkpoint(self) -> Path:
        """Return the checkpoint selected for the next send."""

        data = self.model_box.currentData()
        if data:
            return Path(str(data))
        return self.checkpoint_path

    def selected_host(self) -> str:
        """Return the selected or typed Go address."""

        data = self.go_box.currentData()
        if data:
            return str(data)
        text = self.go_box.currentText().strip()
        if "(" in text and text.endswith(")"):
            return text[text.rfind("(") + 1 : -1].strip()
        return text

    def toggle_send(self, *, session=None) -> None:
        """Start a stream, or stop the stream that is already running."""

        if self._stream_running():
            self.stop_event.set()
            self.busy = True
            self._sync_send_button()
            self.status.showMessage("Stopping")
            return
        if self.cast_server and session is None:
            return
        if self.video_path is None and session is None:
            self.show_error("Select a video before sending.")
            return
        host = self.selected_host()
        if not host:
            if session:
                session.close()
            self.show_error("Select a discovered Go or type its address.")
            return
        focus = None if self.auto_focus.isChecked() else self.focus_slider.value() / 100.0
        options = StreamOptions(
            video=None if session else self.video_path,
            cast_session=session,
            host=host,
            calibration=self.calibration_path,
            offset_x=None if session else self.offset_slider.value(),
            zoom=self.zoom,
            focus=focus,
            depth=float(self.depth_slider.value()),
            ease=float(self.ease_slider.value()),
            volume_db=float(self.volume_slider.value()),
            min_jpeg_quality=self._quality_floor(),
            max_jpeg_quality=self.max_quality_slider.value(),
            video_mbps=self.bandwidth_slider.value() / 10,
            source_percent=self.source_slider.value(),
            transmission_percent=self.transmission_steps[self.transmission_slider.value()],
            loop=self.loop_box.isChecked(),
            checkpoint=self.selected_checkpoint(),
            async_readback=self.async_box.isChecked(),
            jpeg_mode=self.jpeg_mode.currentData(),
        )
        self.stop_event = session.done if session else threading.Event()
        self.cast_box.setEnabled(session is not None)
        self.jpeg_mode.setEnabled(False)
        self.async_box.setEnabled(False)
        self.worker = StreamWorker(options, self.stop_event)
        self.worker.stats.connect(self.on_stats)
        self.worker.navigate.connect(self._navigate_video)
        self.worker.failed.connect(self.on_failed)
        self.worker.finished_ok.connect(self.on_finished)
        self.busy = False
        self.holding_status = False
        self.send_button.setText(STOP_LABEL)
        self.send_button.setEnabled(True)
        self.worker.start()

    def _navigate_video(self, command):
        """Use the same file-switch path as dropping a new clip."""
        if self.sender() != self.worker or self.stop_event.is_set() or not self.video_path:
            return
        try:
            clips = sorted((p for p in self.video_path.parent.iterdir()
                            if p.suffix.lower() in VIDEO_SUFFIXES and p.is_file()),
                           key=lambda p: p.name.casefold())
            index = clips.index(self.video_path) + (1 if command == "next" else -1)
        except (OSError, ValueError) as exc:
            self.show_error(str(exc))
            return
        if 0 <= index < len(clips):
            self.load_video(str(clips[index]))

    def on_stats(self, stats: dict) -> None:
        """Update the statistics table from the sender."""

        self.last_stats = dict(stats)
        self._fill_stats(stats)
        if self.cast_server and "cast_size" in stats and stats["cast_size"] != self.cast_size:
            center = self._center_fraction()
            self.cast_size = stats["cast_size"]
            self._place_offset(self.zoom, center_frac=center)
            self.fit_height_button.setEnabled(True)
        message = str(stats.get("message") or "").strip()
        if message in {"finished", "stopped"} and self._stream_running():
            self.busy = True
            self._sync_send_button()
            self.status.showMessage("Waiting...")
            return
        audio_problem = str(stats.get("audio_error") or "").strip()
        if audio_problem and self.send_button.text() == STOP_LABEL:
            self.status.showMessage(audio_problem)
        elif message and self.send_button.text() == STOP_LABEL:
            self.status.showMessage(message)

    def _retire_worker(self) -> None:
        """Drop the worker only after its thread has stopped, then start a switched clip."""

        self.cast_size = (0, 0)
        self.fit_height_button.setEnabled(self.cast_server is None and self.video_path is not None)
        self.cast_box.setEnabled(True)
        self.jpeg_mode.setEnabled(True)
        self.async_box.setEnabled(True)
        worker = self.worker
        self.worker = None
        if self.cast_server:
            self._place_offset(self.zoom, center_frac=0.5)
        if worker and worker.options.cast_session:
            worker.options.cast_session.close()
        if worker is None:
            self.busy = False
            self._sync_send_button()
            self._start_switched_video()
            return
        self._retired.append(worker)
        self.busy = True
        self._sync_send_button()
        started = False

        def done() -> None:
            nonlocal started
            if started:
                return
            started = True
            if worker in self._retired:
                self._retired.remove(worker)
            self.busy = False
            self._sync_send_button()
            self._start_switched_video()

        worker.finished.connect(done, Qt.ConnectionType.QueuedConnection)
        if worker.isFinished():
            QTimer.singleShot(0, done)

    def _start_switched_video(self) -> None:
        """Start the clip that was dropped while another stream was stopping."""

        if not self.switch_after_stop:
            return
        self.switch_after_stop = False
        self.toggle_send()

    def on_failed(self, message: str) -> None:
        """Show a connection error and restore the Send button."""

        switching = self.switch_after_stop
        self._retire_worker()
        if not switching:
            self.show_error(message)

    def on_finished(self, stats: dict) -> None:
        """Keep the last stats and restore the Send button."""

        self.last_stats = dict(stats)
        self._fill_stats(stats)
        switching = self.switch_after_stop
        self._retire_worker()
        if self.cast_server:
            self.status.showMessage("Ready to cast from Chrome or Edge")
        elif not switching:
            self.status.showMessage(str(stats.get("message") or "Ready"))
            self._poll_hold()

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt override
        self.hold_timer.stop()
        self.cast_timer.stop()
        if self.cast_server:
            self.cast_server.close()
        self.switch_after_stop = False
        if self.worker is not None and self.worker.isRunning():
            self.stop_event.set()
            self.worker.wait(5000)
        for worker in self._retired:
            if worker.isRunning():
                worker.wait(5000)
        super().closeEvent(event)


def parse_gui_args(argv: list[str] | None = None) -> tuple[argparse.Namespace, list[str]]:
    """Read the checkpoint choice and leave Qt arguments for the window."""

    parser = argparse.ArgumentParser(description="Open the Go Realtime Streamer window.")
    parser.add_argument("--model", choices=tuple(MODEL_CHECKPOINTS), help="Released checkpoint: v2, v2m, or v2s")
    parser.add_argument("--checkpoint", type=Path, help="Checkpoint file. Overrides --model.")
    args, unknown = parser.parse_known_args(argv)
    return args, unknown


def launch_checkpoint(args: argparse.Namespace, settings: QSettings | None = None) -> Path:
    """Choose the startup checkpoint from the launch flags, then the saved model."""

    if args.checkpoint is not None or args.model:
        return resolve_checkpoint(args.model, args.checkpoint)
    if settings is not None:
        saved_model = str(settings.value("model") or "").strip()
        if saved_model in MODEL_CHECKPOINTS and MODEL_CHECKPOINTS[saved_model].is_file():
            return MODEL_CHECKPOINTS[saved_model]
        saved_path = str(settings.value("checkpoint") or "").strip()
        if saved_path and Path(saved_path).is_file():
            return Path(saved_path)
    return DEFAULT_CHECKPOINT


def main(argv: list[str] | None = None) -> int:
    """Open the streaming window."""

    args, unknown = parse_gui_args(argv)
    if sys.platform == "win32" and QApplication.instance() is None:
        # Give the streamer its own taskbar identity instead of grouping it with Python.
        import ctypes

        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("GoDepthV2.RealtimeStreamer")
    app = QApplication.instance() or QApplication([sys.argv[0], *unknown])
    app.setWindowIcon(QIcon(str(Path(__file__).with_name("go.svg"))))
    apply_dark_theme(app)
    missing = missing_media_tools()
    if missing:
        names = " and ".join(missing)
        verb = "was" if len(missing) == 1 else "were"
        message = f"{names} {verb} not found on PATH. Install ffmpeg and start the window again."
        print(message, file=sys.stderr)
        QMessageBox.critical(None, "Go Realtime Streamer", message)
        return 1
    settings = QSettings(SETTINGS_ORG, SETTINGS_APP)
    window = StreamWindow(launch_checkpoint(args, settings))
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
