"""FaceCraft Studio (换脸工坊) — window and interaction logic.

Left: the character wall. Centre: start page, stage and timeline, or the camera. Right: close-up, look, export.
All model work happens in fc_workers; this file only holds state and wiring.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import hashlib
import os
import re
import subprocess
import sys
import tempfile
import threading
import uuid
from datetime import datetime
from typing import Dict, List, Optional

import cv2
from PySide6.QtCore import QEvent, QObject, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer, QVideoSink
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QFileDialog, QFrame, QHBoxLayout, QInputDialog, QLabel, QLineEdit,
    QMainWindow, QMenu, QMessageBox, QProgressBar, QPushButton, QScrollArea, QStackedWidget, QVBoxLayout, QWidget,
)

import fc_store as store
import fc_theme as theme
import fc_voice
from fc_record import RecordDialog
from engine import (
    CharacterProfile, FaceCraftEngine, PersonRule, RenderSettings, TimelineSegment, imwrite_unicode, list_macos_cameras,
)
from fc_panels import Backdrop, CharacterDetail, CloseUp, HomePage, LookPicker, PortraitTile, Switch, tile_grid
from fc_widgets import (
    IMAGE_EXTS, VIDEO_EXTS, LabeledSlider, Segmented, Stage, Timeline, avatar, fmt_time, icon_button, rule,
    section_label,
)
from fc_workers import (
    CameraWorker, Media, Plan, PreviewRequest, PreviewResult, ProbeWorker, RenderWorker, StripWorker, StudioWorker,
    VoicePreviewWorker,
    VoiceSampleWorker,
)

DEFAULT_OUTPUT_DIR = os.path.expanduser("~/Movies/换脸工坊")
IMAGE_FILTER = "图片 (" + " ".join(f"*{e}" for e in IMAGE_EXTS) + ")"
MEDIA_FILTER = "视频和图片 (" + " ".join(f"*{e}" for e in VIDEO_EXTS + IMAGE_EXTS) + ")"
VOICE_FILTER = "录音或视频 (" + " ".join(f"*{e}" for e in fc_voice.AUDIO_EXTS + VIDEO_EXTS) + ")"
SAMPLE_SECONDS = 3.0

ENHANCER_LABELS = {"None": "不用", "GPEN-512": "GPEN（慢，对比更强）", "GFPGAN-1024": "GFPGAN（推荐）"}
SMOOTHERS = ("GFPGAN-1024", "GPEN-512")
# extra clarity, colour, mouth, sharpness, then what the look itself does to every face
PRESETS = {
    "natural": (0, 35, 0, 0, dict(detail=2, texture=1.0, occlusion=True)),
    "sharp": (55, 35, 0, 0, dict(detail=2, texture=1.0, occlusion=True)),
    "fast": (0, 35, 0, 0, dict(texture=1.0, occlusion=True)),
}
LOOKS = [
    ("natural", "自然", "真实皮肤", "毛孔和发丝都留着，最像真人。推荐"),
    ("sharp", "精修", "五官更清楚", "在自然的基础上再修一遍，适合特写，会慢一倍左右"),
    ("fast", "快速", "先出小样", "比自然快几倍，先看看整体"),
]
# Hands and hair in front of the face cost the smooth preview a fifth of its speed, so only the others mind them.
# The camera has its own quality, so trying things out live never changes how films are exported.
LIVE_LOOKS = {"smooth": dict(texture=1.0), "fine": dict(detail=2, occlusion=True)}


def look_settings(key: str, enhancer: str) -> RenderSettings:
    clarity, colour, _mouth, _sharp, extra = PRESETS[key]
    return RenderSettings(enhancer=enhancer, enhance_strength=clarity / 100.0, color_match=colour / 100.0, **extra)


def hide_native_title(window: QWidget) -> None:
    """macOS would print the window title right on top of ours. It stays in the Dock and the Window menu."""
    if sys.platform != "darwin" or QApplication.platformName() != "cocoa":
        return
    objc = ctypes.cdll.LoadLibrary(ctypes.util.find_library("objc"))
    objc.sel_registerName.restype = ctypes.c_void_p
    objc.sel_registerName.argtypes = [ctypes.c_char_p]
    address = ctypes.cast(objc.objc_msgSend, ctypes.c_void_p).value
    get = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(address)
    put = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_long)(address)
    native = get(int(window.winId()), objc.sel_registerName(b"window"))
    if native:
        put(native, objc.sel_registerName(b"setTitleVisibility:"), 1)  # NSWindowTitleHidden


class _CameraNames(QObject):
    ready = Signal(object, object)


class FaceCraftWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("换脸工坊")
        self.setMinimumSize(1180, 760)
        if hasattr(Qt.WindowType, "ExpandedClientAreaHint"):
            self.setWindowFlag(Qt.WindowType.ExpandedClientAreaHint, True)
            self.setWindowFlag(Qt.WindowType.NoTitleBarBackgroundHint, True)
            self.setAttribute(Qt.WidgetAttribute.WA_ContentsMarginsRespectsSafeArea, False)

        self.prefs = store.load_settings()
        self.engine = FaceCraftEngine()
        self.characters: Dict[str, CharacterProfile] = {
            c.id: c for c in store.load_characters(list(self.prefs.get("order", [])))}
        self.media: Optional[Media] = None
        first = next(iter(self.characters), None)
        self.segments: List[TimelineSegment] = [TimelineSegment(0.0, 0.0, first)]
        self.rules: List[PersonRule] = []
        self.result: Optional[PreviewResult] = None
        self.output_dir = str(self.prefs.get("output_dir") or DEFAULT_OUTPUT_DIR)
        self.last_output: Optional[str] = None
        self.sample_path: Optional[str] = None
        self.render: Optional[RenderWorker] = None
        self.render_is_sample = False
        self.camera: Optional[CameraWorker] = None
        self.camera_indices: List[int] = []
        self.look = "natural"
        self.recording_path = ""
        self._live_count = 0
        self._live_note = ""
        self._new_media = False
        self._token = 0
        self._threads: List = []

        self.worker = StudioWorker(self.engine)
        self.worker.frameReady.connect(self._on_frame)
        self.worker.previewReady.connect(self._on_preview)
        self.worker.photosReady.connect(self._on_photos)
        self.worker.looksReady.connect(lambda pictures: self.preset.set_pictures(pictures))
        self.worker.failed.connect(self._on_worker_failed)
        self.worker.start()

        self._preview_timer = QTimer(self, singleShot=True, interval=90)
        self._preview_timer.timeout.connect(lambda: self._request_preview(True))
        self._save_timer = QTimer(self, singleShot=True, interval=600)
        self._save_timer.timeout.connect(self._save_prefs)

        self.player = QMediaPlayer(self)
        self.audio = QAudioOutput(self)
        self.sink = QVideoSink(self)
        self.player.setAudioOutput(self.audio)
        self.player.setVideoSink(self.sink)
        self.sink.videoFrameChanged.connect(self._on_movie_frame)
        self.player.mediaStatusChanged.connect(self._on_player_status)
        self.player.positionChanged.connect(self._on_player_position)
        self._playing_source = False
        self._start_at = 0

        self._voice_busy, self._heard = False, ""
        self.voice_player = QMediaPlayer(self)
        self.voice_audio = QAudioOutput(self)
        self.voice_player.setAudioOutput(self.voice_audio)

        self._build_ui()
        self._restore_look()
        self._show_recent()
        self._refresh_characters()
        self._refresh_timeline()
        self._refresh_actions()
        self._show_play_state()
        self._shortcuts()
        QApplication.instance().installEventFilter(self)
        QApplication.styleHints().colorSchemeChanged.connect(lambda _s: self._retheme())
        size = self.prefs.get("window") or [1400, 900]
        self.resize(int(size[0]), int(size[1]))

    # ── Layout ───────────────────────────────────────────────────────────

    def _build_ui(self) -> None:
        self.backdrop = root = Backdrop()
        root.setAttribute(Qt.WidgetAttribute.WA_ContentsMarginsRespectsSafeArea, False)
        self.setCentralWidget(root)
        page = QVBoxLayout(root)
        page.setContentsMargins(14, 3, 14, 14)
        page.setSpacing(10)
        page.addLayout(self._build_top())
        row = QHBoxLayout()
        row.setSpacing(14)
        row.addWidget(self._build_sidebar())
        self.home = HomePage()
        self.home.fileDropped.connect(self._open_media)
        self.home.openRequested.connect(self._pick_media)
        self.home.cameraRequested.connect(lambda: (self.mode.select("camera"), self._on_mode("camera")))
        self.work = self._build_studio()
        self.centre = QStackedWidget()
        for widget in (self.work, self._build_camera(), self.home):
            self.centre.addWidget(widget)
        self.centre.setCurrentWidget(self.home)
        row.addWidget(self.centre, 1)
        row.addWidget(self._build_inspector())
        page.addLayout(row, 1)

    def _build_top(self) -> QHBoxLayout:
        top = QHBoxLayout()
        top.setContentsMargins(78, 0, 0, 0)  # room for the window buttons
        left = QWidget()
        names = QHBoxLayout(left)
        names.setContentsMargins(0, 0, 0, 0)
        names.setSpacing(10)
        brand = QLabel("换脸工坊")
        brand.setObjectName("brand")
        self.lbl_media = QLabel("")
        self.lbl_media.setObjectName("title")
        self.lbl_detail = QLabel("")
        self.lbl_detail.setObjectName("muted")
        for label in (brand, self.lbl_media, self.lbl_detail):
            names.addWidget(label)
        names.addStretch(1)
        self.mode = Segmented([("studio", "视频 / 图片", "给视频或图片换脸"), ("camera", "摄像头", "实时预览、拍照、录一段")])
        self.mode.select("studio")
        self.mode.changed.connect(self._on_mode)
        right = QWidget()
        actions = QHBoxLayout(right)
        actions.setContentsMargins(0, 0, 0, 0)
        actions.addStretch(1)
        self.btn_open = QPushButton("换素材")
        self.btn_open.setIcon(theme.icon("film"))
        self.btn_open.setProperty("iconName", "film")
        self.btn_open.setProperty("iconTint", "text")
        self.btn_open.clicked.connect(self._pick_media)
        actions.addWidget(self.btn_open)
        top.addWidget(left, 1)
        top.addWidget(self.mode)
        top.addWidget(right, 1)
        top.setSpacing(12)
        right.setMinimumWidth(76)
        return top

    @staticmethod
    def _panel(width: int):
        panel = QFrame()
        panel.setObjectName("panel")
        panel.setFixedWidth(width)
        box = QVBoxLayout(panel)
        box.setContentsMargins(15, 14, 15, 15)
        box.setSpacing(10)
        return panel, box

    def _build_sidebar(self) -> QWidget:
        panel, box = self._panel(272)
        head = QHBoxLayout()
        head.addWidget(section_label("换成谁"))
        head.addStretch(1)
        self.lbl_count = QLabel("")
        self.lbl_count.setObjectName("muted")
        head.addWidget(self.lbl_count)
        box.addLayout(head)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        inner = QWidget()
        column = QVBoxLayout(inner)
        column.setContentsMargins(0, 0, 0, 0)
        holder, self.wall = tile_grid()
        column.addWidget(holder)
        column.addStretch(1)
        scroll.setWidget(inner)
        box.addWidget(scroll, 1)
        self.detail = CharacterDetail(fc_voice.available())
        self.detail.addPhotos.connect(self._pick_more_photos)
        self.detail.voiceMenu.connect(self._on_voice_menu)
        self.detail.hear.connect(lambda cid: self._hear(self.characters[cid].voice_path))
        self.detail.more.connect(self._on_card_menu)
        box.addWidget(self.detail)
        return panel

    @staticmethod
    def _float_bar(buttons) -> QFrame:
        bar = QFrame()
        bar.setObjectName("floatbar")
        row = QHBoxLayout(bar)
        row.setContentsMargins(5, 4, 5, 4)
        row.setSpacing(2)
        for button in buttons:
            button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            row.addWidget(button)
        return bar

    def _build_studio(self) -> QWidget:
        page = QWidget()
        box = QVBoxLayout(page)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(8)

        self.stage = Stage()
        self.stage.fileDropped.connect(self._open_media)
        self.stage.openRequested.connect(self._pick_media)
        self.stage.faceClicked.connect(self._on_face_clicked)
        self.stage.stopPlayback.connect(self._stop_movie)
        self.btn_original = QPushButton("按住看原片")
        self.btn_original.setToolTip("也可以按住 X 键")
        self.btn_original.pressed.connect(lambda: self._show_original(True))
        self.btn_original.released.connect(lambda: self._show_original(False))
        self.btn_compare = QPushButton("左右对比")
        self.btn_compare.setToolTip("中间的线可以拖（C）")
        self.btn_compare.setCheckable(True)
        self.btn_compare.toggled.connect(self._on_compare)
        self.btn_zoom = QPushButton("放大看脸")
        self.btn_zoom.setToolTip("Z")
        self.btn_zoom.setCheckable(True)
        self.btn_zoom.toggled.connect(self._on_zoom)
        self.stage.set_toolbar(self._float_bar((self.btn_original, self.btn_compare, self.btn_zoom)))
        box.addWidget(self.stage, 1)

        self.message = QLabel("")
        self.message.setObjectName("muted")
        self.btn_clear_rules = QPushButton("取消按人指定")
        self.btn_clear_rules.setObjectName("link")
        self.btn_clear_rules.clicked.connect(self._clear_rules)
        line = QHBoxLayout()
        line.setContentsMargins(10, 0, 10, 0)
        line.addWidget(self.message, 1)
        line.addWidget(self.btn_clear_rules)
        box.addLayout(line)

        self.transport = QFrame()
        self.transport.setObjectName("panel")
        controls = QVBoxLayout(self.transport)
        controls.setContentsMargins(10, 10, 10, 10)
        controls.setSpacing(8)
        bar = QHBoxLayout()
        bar.setContentsMargins(5, 0, 5, 0)
        bar.setSpacing(6)
        self.btn_play_source = QPushButton()
        self.btn_play_source.setObjectName("play")
        self.btn_play_source.setFixedSize(38, 38)
        self.btn_play_source.setToolTip("播放原片（空格）")
        self.btn_play_source.setAccessibleName("播放原片")
        self.btn_play_source.clicked.connect(self._toggle_source)
        self.btn_prev = icon_button("prev", "上一帧（←，按住 Shift 跳 1 秒）", on_click=lambda: self._step(-1))
        self.btn_next = icon_button("next", "下一帧（→，按住 Shift 跳 1 秒）", on_click=lambda: self._step(1))
        self.lbl_time = QLabel("00:00.0")
        self.lbl_time.setObjectName("clock")
        self.lbl_total = QLabel("")
        self.lbl_total.setObjectName("muted")
        self.btn_split = QPushButton("从这里换人")
        self.btn_split.setIcon(theme.icon("cut"))
        self.btn_split.setProperty("iconName", "cut")
        self.btn_split.setProperty("iconTint", "text")
        self.btn_split.setToolTip("在当前位置切一刀，再点左边的角色，后面这段就换成 TA（S）")
        self.btn_split.clicked.connect(self._split_here)
        self.btn_sample = QPushButton(f"试看换好的 {SAMPLE_SECONDS:.0f} 秒")
        self.btn_sample.setToolTip("从当前位置渲染一小段并播放，满意了再导出整片")
        self.btn_sample.clicked.connect(self._render_sample)
        for widget in (self.btn_play_source, self.btn_prev, self.btn_next, self.lbl_time, self.lbl_total):
            bar.addWidget(widget)
        bar.addStretch(1)
        bar.addWidget(self.btn_split)
        bar.addWidget(self.btn_sample)
        controls.addLayout(bar)
        self.timeline = Timeline()
        self.timeline.scrubbed.connect(self._on_scrub)
        self.timeline.released.connect(lambda sec: self._seek(sec))
        self.timeline.segmentMoved.connect(self._on_segment_moved)
        self.timeline.segmentMenu.connect(self._on_segment_menu)
        controls.addWidget(self.timeline)
        box.addWidget(self.transport)
        return page

    def _build_camera(self) -> QWidget:
        page = QWidget()
        box = QVBoxLayout(page)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(8)
        self.live = Stage()
        self.live.setAcceptDrops(False)
        self.live.empty_title, self.live.empty_hint = "点一下，打开摄像头", "画面只在这台 Mac 上处理"
        self.live.openRequested.connect(self._toggle_camera)
        self.btn_snap = QPushButton("拍一张")
        self.btn_snap.setToolTip("按最高画质单独算一张，比预览清楚")
        self.btn_snap.clicked.connect(self._snap)
        self.btn_record = QPushButton("录一段")
        self.btn_record.setToolTip("录下摄像头原片和麦克风，停下后用高画质换脸导出")
        self.btn_record.clicked.connect(self._toggle_recording)
        self.btn_camera = QPushButton("关闭摄像头")
        self.btn_camera.clicked.connect(self._toggle_camera)
        self.live_bar = self._float_bar((self.btn_snap, self.btn_record, self.btn_camera))
        self.live.set_toolbar(self.live_bar)
        self.live_bar.hide()
        box.addWidget(self.live, 1)
        self.lbl_live = QLabel("")
        self.lbl_live.setObjectName("muted")
        self.lbl_live.setAlignment(Qt.AlignmentFlag.AlignCenter)
        box.addWidget(self.lbl_live)
        return page

    def _build_inspector(self) -> QWidget:
        panel, box = self._panel(306)
        self.inspector = QStackedWidget()
        self.inspector.addWidget(self._build_look_page())
        self.inspector.addWidget(self._build_live_page())
        box.addWidget(self.inspector, 1)
        box.addWidget(self._build_export())
        self._show_output_dir()
        return panel

    def _build_look_page(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        inner = QWidget()
        box = QVBoxLayout(inner)
        box.setContentsMargins(0, 0, 2, 0)
        box.setSpacing(10)
        box.addWidget(section_label("脸部特写"))
        self.closeup = CloseUp()
        box.addWidget(self.closeup)
        box.addSpacing(2)
        box.addWidget(section_label("效果"))
        self.preset = LookPicker(LOOKS)
        self.preset.changed.connect(self._apply_preset)
        box.addWidget(self.preset)
        self.s_clarity = LabeledSlider("再清楚一点", 0, "往上加会更清楚，也更像修过的皮肤，导出会慢一倍左右")
        self.s_color = LabeledSlider("贴合原片光线", 35, "让新脸的肤色和明暗跟着原片走")
        for slider in (self.s_clarity, self.s_color):
            slider.changed.connect(self._on_look_changed)
            box.addWidget(slider)

        self.btn_more = QPushButton("更多调节")
        self.btn_more.setObjectName("link")
        self.btn_more.setCheckable(True)
        self.btn_more.toggled.connect(self._on_more)
        self.more = QWidget()
        more = QVBoxLayout(self.more)
        more.setContentsMargins(0, 0, 0, 0)
        more.setSpacing(8)
        self.s_mouth = LabeledSlider("保留原来的嘴", 0, "说话时嘴有点糊，就拉到 15–25")
        self.s_sharp = LabeledSlider("锐化", 0, "轻微加一点就够")
        self.cb_enhancer = QComboBox()
        for key in self.engine.available_enhancers():
            if key != "None":
                self.cb_enhancer.addItem(ENHANCER_LABELS.get(key, key), key)
        self._set_enhancer(SMOOTHERS)
        self.cb_enhancer.currentIndexChanged.connect(self._on_look_changed)
        self.chk_smooth = Switch("稳住脸，防抖动")
        self.chk_cap = Switch("60 帧素材按 30 帧导出")
        self.chk_audio = Switch("保留声音")
        for slider in (self.s_mouth, self.s_sharp):
            slider.changed.connect(self._on_look_changed)
            more.addWidget(slider)
        more.addWidget(QLabel("「再清楚一点」用哪个模型"))
        more.addWidget(self.cb_enhancer)
        for check in (self.chk_smooth, self.chk_cap, self.chk_audio):
            check.setChecked(True)
            check.toggled.connect(self._on_voice_toggled)
            more.addWidget(check)
        self.more.hide()

        self.voice_box = QFrame()
        self.voice_box.setObjectName("inset")
        voice = QVBoxLayout(self.voice_box)
        voice.setContentsMargins(12, 9, 12, 9)
        voice.setSpacing(4)
        self.chk_voice = Switch("声音也换成 TA 的")
        self.chk_voice.setChecked(True)
        self.chk_voice.toggled.connect(self._on_voice_toggled)
        voice.addWidget(self.chk_voice)
        self.lbl_voice = QLabel("")
        self.lbl_voice.setObjectName("muted")
        self.lbl_voice.setWordWrap(True)
        voice.addWidget(self.lbl_voice)
        self.btn_hear_new = QPushButton("先听 8 秒换好的声音")
        self.btn_hear_new.setToolTip("从播放头这里开始，只换声音，不用等画面")
        self.btn_hear_new.clicked.connect(self._hear_new_voice)
        voice.addWidget(self.btn_hear_new)
        self.voice_box.setVisible(fc_voice.available())
        box.addWidget(self.voice_box)
        box.addWidget(self.btn_more)
        box.addWidget(self.more)
        box.addStretch(1)
        scroll.setWidget(inner)
        return scroll

    def _build_live_page(self) -> QWidget:
        page = QWidget()
        box = QVBoxLayout(page)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(10)
        box.addWidget(section_label("实时画质"))
        self.live_look = Segmented([("smooth", "流畅", "一秒二十多帧，推荐"), ("fine", "清晰", "更清楚，但一秒只有几帧")])
        self.live_look.select("smooth")
        self.live_look.changed.connect(lambda _k: self._configure_camera())
        box.addWidget(self.live_look)
        self.s_live_color = LabeledSlider("贴合现场光线", 35, "让新脸的肤色和明暗跟着现场走")
        self.s_live_color.changed.connect(self._configure_camera)
        box.addWidget(self.s_live_color)
        box.addSpacing(4)
        box.addWidget(section_label("摄像头"))
        self.cb_camera = QComboBox()
        box.addWidget(self.cb_camera)
        self.chk_mirror = Switch("像照镜子一样左右翻转")
        self.chk_mirror.setChecked(True)
        self.chk_mirror.toggled.connect(self._configure_camera)
        box.addWidget(self.chk_mirror)
        box.addSpacing(6)
        note = QFrame()
        note.setObjectName("inset")
        inside = QVBoxLayout(note)
        inside.setContentsMargins(13, 11, 13, 12)
        inside.setSpacing(5)
        inside.addWidget(section_label("想要高画质，就录一段"))
        text = QLabel("预览要跟得上你的动作，画质只能到这里。点「录一段」，停下后会自动打开这段，"
                      "再用「自然」或「精修」导出，声音也能一起换。")
        text.setObjectName("muted")
        text.setWordWrap(True)
        inside.addWidget(text)
        box.addWidget(note)
        box.addStretch(1)
        return page

    def _build_export(self) -> QWidget:
        self.export_box = QWidget()
        export = QVBoxLayout(self.export_box)
        export.setContentsMargins(0, 0, 0, 0)
        export.setSpacing(8)
        export.addWidget(rule())
        self.progress = QProgressBar()
        self.progress.setTextVisible(False)
        self.progress.hide()
        export.addWidget(self.progress)
        self.lbl_progress = QLabel("")
        self.lbl_progress.setObjectName("muted")
        self.lbl_progress.setWordWrap(True)
        self.lbl_progress.hide()
        export.addWidget(self.lbl_progress)
        self.done_row = QWidget()
        done = QHBoxLayout(self.done_row)
        done.setContentsMargins(0, 0, 0, 0)
        self.btn_play = QPushButton("播放成片")
        self.btn_play.clicked.connect(lambda: self._play(self.last_output, loop=False))
        self.btn_reveal = QPushButton("在访达中显示")
        self.btn_reveal.clicked.connect(lambda: self.last_output and subprocess.Popen(["open", "-R", self.last_output]))
        done.addWidget(self.btn_play)
        done.addWidget(self.btn_reveal)
        self.done_row.hide()
        export.addWidget(self.done_row)
        self.btn_export = QPushButton("导出成片")
        self.btn_export.setObjectName("primary")
        self.btn_export.setToolTip("⌘E")
        self.btn_export.clicked.connect(self._on_export_clicked)
        export.addWidget(self.btn_export)
        self.btn_dir = QPushButton()
        self.btn_dir.setObjectName("link")
        self.btn_dir.clicked.connect(self._pick_output_dir)
        export.addWidget(self.btn_dir)
        return self.export_box

    def _shortcuts(self) -> None:
        for keys, action in (
            ("Ctrl+O", self._pick_media), ("Ctrl+E", self._on_export_clicked), ("Left", lambda: self._step(-1)),
            ("Right", lambda: self._step(1)), ("Shift+Left", lambda: self._step(-1, True)),
            ("Shift+Right", lambda: self._step(1, True)), ("C", self.btn_compare.toggle), ("Z", self.btn_zoom.toggle),
            ("S", self._split_here), ("Escape", self._stop_movie),
        ):
            QShortcut(QKeySequence(keys), self, activated=action)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        hide_native_title(self)

    def eventFilter(self, watched, event) -> bool:
        """Space plays, holding X shows the original, whatever has the focus."""
        if (event.type() in (QEvent.Type.KeyPress, QEvent.Type.KeyRelease)
                and event.key() in (Qt.Key.Key_Space, Qt.Key.Key_X) and not event.modifiers()
                and self.centre.currentIndex() == 0 and self.isActiveWindow()
                and not isinstance(QApplication.focusWidget(), QLineEdit)):
            down = event.type() == QEvent.Type.KeyPress
            if not event.isAutoRepeat():
                if event.key() == Qt.Key.Key_X:
                    self._show_original(down)
                elif down:
                    self._toggle_source()
            return True
        return super().eventFilter(watched, event)

    def _retheme(self) -> None:
        theme.apply_scheme(QApplication.instance())
        for button in self.findChildren(QPushButton):
            if button.property("iconName"):
                button.setIcon(theme.icon(button.property("iconName"), button.property("iconTint")))
        self.backdrop.retheme()
        self._refresh_characters()
        self._show_play_state()
        for widget in self.findChildren(QWidget):
            widget.update()

    def _say(self, text: str, warn: bool = False) -> None:
        self.message.setObjectName("warn" if warn else "muted")
        self.message.style().unpolish(self.message)
        self.message.style().polish(self.message)
        self.message.setText(text)
        self.message.setVisible(bool(text))

    # ── Look & preferences ───────────────────────────────────────────────

    def _set_enhancer(self, wanted) -> None:
        for key in wanted:
            index = self.cb_enhancer.findData(key)
            if index >= 0:
                self.cb_enhancer.blockSignals(True)
                self.cb_enhancer.setCurrentIndex(index)
                self.cb_enhancer.blockSignals(False)
                return

    def _apply_preset(self, key: str) -> None:
        clarity, colour, mouth, sharp, _extra = PRESETS[key]
        self.look = key
        for slider, value in ((self.s_clarity, clarity), (self.s_color, colour),
                              (self.s_mouth, mouth), (self.s_sharp, sharp)):
            slider.default = value
            slider.set_silently(value)
        self._on_look_changed()

    def _on_look_changed(self, *_args) -> None:
        self.preset.select(self.look)
        self._preview_timer.start()
        self._save_timer.start()

    def _on_more(self, on: bool) -> None:
        self.more.setVisible(on)
        self.btn_more.setText("收起" if on else "更多调节")

    def _settings(self) -> RenderSettings:
        return RenderSettings(
            enhancer=self.cb_enhancer.currentData() or "None",
            enhance_strength=self.s_clarity.value() / 100.0,
            color_match=self.s_color.value() / 100.0,
            mouth_mask=self.s_mouth.value() / 100.0,
            sharpness=self.s_sharp.value() / 100.0,
            temporal_smooth=self.chk_smooth.isChecked(),
            cap_30fps=self.chk_cap.isChecked(),
            keep_audio=self.chk_audio.isChecked(),
            **PRESETS[self.look][4],
        )

    def _restore_look(self) -> None:
        self.worker.looks = {key: look_settings(key, self.cb_enhancer.currentData() or "None") for key in PRESETS}
        self._apply_preset("natural")
        saved = self.prefs.get("studio_look")
        if isinstance(saved, dict):
            try:
                self._apply_preset(saved["base"] if saved["base"] in PRESETS else "natural")
                self._set_enhancer([saved["enhancer"]])
                for slider, key in ((self.s_clarity, "clarity"), (self.s_color, "color"),
                                    (self.s_mouth, "mouth"), (self.s_sharp, "sharp")):
                    slider.set_silently(int(saved[key]))
                for check, key in ((self.chk_smooth, "smooth"), (self.chk_cap, "cap"),
                                   (self.chk_audio, "audio"), (self.chk_voice, "voice")):
                    check.setChecked(bool(saved[key]))
            except (KeyError, TypeError, ValueError):
                self._apply_preset("natural")
        self._preview_timer.stop()

    def _save_prefs(self) -> None:
        self.prefs.pop("look", None)  # older versions let the camera overwrite the export quality here
        self.prefs.update(
            order=list(self.characters), output_dir=self.output_dir, window=[self.width(), self.height()],
            studio_look=dict(base=self.look, enhancer=self.cb_enhancer.currentData(), clarity=self.s_clarity.value(),
                             color=self.s_color.value(), mouth=self.s_mouth.value(), sharp=self.s_sharp.value(),
                             smooth=self.chk_smooth.isChecked(), cap=self.chk_cap.isChecked(),
                             audio=self.chk_audio.isChecked(), voice=self.chk_voice.isChecked()))
        store.save_settings(self.prefs)

    # ── Recently used ────────────────────────────────────────────────────

    def _recent(self) -> List[str]:
        saved = self.prefs.get("recent")
        return [p for p in saved if isinstance(p, str)] if isinstance(saved, list) else []

    @staticmethod
    def _recent_thumb(path: str) -> str:
        return os.path.join(store.DATA_DIR, "recent", hashlib.sha1(path.encode()).hexdigest()[:16] + ".jpg")

    def _remember(self, path: str, frame) -> None:
        h, w = frame.shape[:2]
        k = 320 / max(w, 1)
        thumb = self._recent_thumb(path)
        os.makedirs(os.path.dirname(thumb), exist_ok=True)
        imwrite_unicode(thumb, cv2.resize(frame, (320, max(1, int(h * k))), interpolation=cv2.INTER_AREA))
        before = self._recent()
        kept = [path] + [p for p in before if p != path]
        for old in kept[8:]:
            if os.path.isfile(self._recent_thumb(old)):
                os.remove(self._recent_thumb(old))
        self.prefs["recent"] = kept[:8]
        self._save_timer.start()

    def _show_recent(self) -> None:
        self.home.set_recent([(p, self._recent_thumb(p)) for p in self._recent()
                              if os.path.isfile(p) and os.path.isfile(self._recent_thumb(p))])

    # ── Characters ───────────────────────────────────────────────────────

    def _tint(self, char_id: Optional[str]) -> str:
        if not char_id or char_id not in self.characters:
            return "#7B828E"
        return theme.CHARACTER_COLORS[list(self.characters).index(char_id) % len(theme.CHARACTER_COLORS)]

    def _name(self, char_id: Optional[str]) -> str:
        char = self.characters.get(char_id) if char_id else None
        return char.name if char else "原脸"

    def _active_segment(self) -> int:
        position = self.timeline.position if self.media and not self.media.is_image else 0.0
        return max((i for i, s in enumerate(self.segments) if s.start_sec <= position + 1e-6), default=0)

    def _active_id(self) -> Optional[str]:
        return self.segments[self._active_segment()].character_id

    def _refresh_characters(self) -> None:
        while self.wall.count():
            widget = self.wall.takeAt(0).widget()
            if widget:
                widget.hide()
                widget.deleteLater()
        active = self._active_id()
        tiles = [PortraitTile(c.id, c.name, "char", c.thumb_bgr, self._tint(c.id), c.id == active,
                              bool(c.voice_path), len(c.ref_embeddings)) for c in self.characters.values()]
        for i, tile in enumerate(tiles):
            self.wall.addWidget(tile, i // 2, i % 2)
        row = (len(tiles) + 1) // 2
        extra = [PortraitTile("", "新角色", "add")]
        if self.characters:
            extra.append(PortraitTile("", "原脸", "none", selected=active is None))
        for i, tile in enumerate(extra):
            self.wall.addWidget(tile, row, i, 1, 1 if len(extra) > 1 else 2)
        for tile in tiles + extra:
            tile.clicked.connect(self._on_card if tile.kind != "add" else lambda _cid: self._add_character())
            tile.menuRequested.connect(self._on_card_menu)
            tile.photosDropped.connect(lambda cid, files: self._read_photos(files, cid or None))
            tile.voiceDropped.connect(lambda cid, path: self._read_voice(cid, [path]))
        self.lbl_count.setText(f"{len(tiles)} 个角色" if tiles else "")
        char = self.characters.get(active or "")
        self.detail.show_character(char, self._photo_tip(char) if char else "")
        self.home.fan.set_people([(c.thumb_bgr, self._tint(c.id)) for c in self.characters.values()])
        self.timeline.faces = {c.name: avatar(c.thumb_bgr, 22) for c in self.characters.values()}
        self.timeline.faces["原脸"] = avatar(None, 22)
        self._shown_active = active

    @staticmethod
    def _photo_tip(char: CharacterProfile) -> str:
        small = char.thumb_bgr is not None and min(char.thumb_bgr.shape[:2]) < 180
        if len(char.ref_embeddings) < 2:
            return "只有 1 张" + ("，而且脸有点小" if small else "") + "。再加 2–3 张不同角度的，转头会更像"
        return "照片里的脸有点小，换张清楚的会更像" if small else ""

    def _on_card(self, char_id: str) -> None:
        self.segments[self._active_segment()].character_id = char_id or None
        self._refresh_characters()
        self._refresh_timeline()
        self._refresh_actions()
        self._configure_camera()
        if self.rules and not any(r.follow_timeline for r in self.rules):
            self._say("现在是按人指定的，点画面里的脸来换；想恢复自动，点右边「取消按人指定」")
        self._request_preview(True)

    def _add_character(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(self, "选同一个人的照片（可以多选）", "", IMAGE_FILTER)
        if files:
            self._read_photos(files, None)

    def _read_photos(self, files: List[str], char_id: Optional[str]) -> None:
        char = self.characters.get(char_id) if char_id else None
        paths = (list(char.image_paths) if char else []) + list(files)
        self.stage.set_busy("正在看照片…")
        self.worker.request_photos((char_id if char else None, list(files)), paths)

    def _on_photos(self, context, reports) -> None:
        char_id, files = context
        self.stage.set_busy("")
        fresh = [r for r in reports if r.path in files]
        problems = [f"{os.path.basename(r.path)}：{r.note}" for r in fresh if r.note]
        if not any(r.used for r in fresh):
            QMessageBox.information(self, "照片用不了", "\n".join(problems) or "没找到清楚的人脸，换一张正脸照试试。")
            return
        old = self.characters.get(char_id) if char_id else None
        if old:
            name = old.name
        else:
            guess = os.path.splitext(os.path.basename(files[0]))[0]
            # a real name, not something a camera or an app made up
            guess = guess if re.fullmatch(r"[\u4e00-\u9fff·]{2,6}|[A-Za-z]{2,10}", guess) else ""
            name, ok = QInputDialog.getText(self, "新建角色", "叫什么名字？", text=guess or f"角色 {len(self.characters) + 1}")
            if not ok:
                return
            name = name.strip() or f"角色 {len(self.characters) + 1}"
        try:
            char = store.character_from_reports(name, reports, char_id)
        except OSError as exc:
            QMessageBox.warning(self, "没保存成功", str(exc))
            return
        if char is None:
            return
        was_empty = not self.characters
        self.characters[char.id] = char
        if was_empty or (not old and self._active_id() is None and len(self.segments) == 1):
            self.segments[self._active_segment()].character_id = char.id
        self._refresh_all()
        self._save_prefs()
        self._configure_camera()
        used = sum(r.used for r in fresh)
        text = f"{char.name}：用上了 {used} 张照片"
        self._say(text + ("。" + "；".join(problems) if problems else ""), warn=bool(problems))
        self._request_preview(True)

    def _on_card_menu(self, char_id: str, pos) -> None:
        char = self.characters.get(char_id)
        if not char:
            return
        menu = QMenu(self)
        menu.addAction("加照片…", lambda: self._pick_more_photos(char_id))
        if fc_voice.available():
            self._fill_voice_menu(menu.addMenu("换个声音" if char.voice_path else "加声音"), char)
        menu.addAction("改名…", lambda: self._rename(char_id))
        menu.addSeparator()
        menu.addAction("删除角色…", lambda: self._delete_character(char_id))
        menu.exec(pos)

    def _fill_voice_menu(self, menu: QMenu, char: CharacterProfile) -> None:
        menu.addAction("现在录一段…", lambda: self._record_voice(char.id, False))
        menu.addAction("选录音文件…", lambda: self._pick_voice(char.id, False))
        if store.voice_sources(char.id):
            menu.addSeparator()
            menu.addAction("再加一段，让 TA 更像：现在录…", lambda: self._record_voice(char.id, True))
            menu.addAction("再加一段，让 TA 更像：选文件…", lambda: self._pick_voice(char.id, True))
        menu.addSeparator()
        for label, path in fc_voice.builtin_samples():
            menu.addAction(label, lambda p=path: self._read_voice(char.id, [p], agreed=True))
        if char.voice_path:
            menu.addSeparator()
            menu.addAction("去掉声音", lambda: self._drop_voice(char.id))

    def _on_voice_menu(self, char_id: str, pos) -> None:
        menu = QMenu(self)
        self._fill_voice_menu(menu, self.characters[char_id])
        menu.exec(pos)

    def _pick_more_photos(self, char_id: str) -> None:
        files, _ = QFileDialog.getOpenFileNames(self, "加几张不同角度的照片", "", IMAGE_FILTER)
        if files:
            self._read_photos(files, char_id)

    def _pick_voice(self, char_id: str, add: bool) -> None:
        files, _ = QFileDialog.getOpenFileNames(self, "选录音，可以一次选几段（同一个人说话，最好没有配乐）", "", VOICE_FILTER)
        if files:
            self._read_voice(char_id, files, add)

    def _record_voice(self, char_id: str, add: bool) -> None:
        if self._rendering():
            return
        self._stop_movie()
        dialog = RecordDialog(self.characters[char_id].name, self)
        if dialog.exec() == RecordDialog.DialogCode.Accepted and dialog.path:
            self._read_voice(char_id, [dialog.path], add, agreed=True, throw_away=True)

    def _may_use_voice(self) -> bool:
        box = QMessageBox(self)
        box.setText("这个声音可以用吗？")
        box.setInformativeText("要是你本人的声音，或者对方知道会拿来变声，并且同意了。")
        yes = box.addButton("可以用", QMessageBox.ButtonRole.AcceptRole)
        box.addButton("先不用", QMessageBox.ButtonRole.RejectRole)
        box.exec()
        return box.clickedButton() is yes

    def _read_voice(self, char_id: str, files: List[str], add: bool = False, agreed: bool = False,
                    throw_away: bool = False) -> None:
        if self._rendering() or not fc_voice.available() or self._voice_busy:
            return
        if not agreed and not self._may_use_voice():
            return
        self._voice_busy = True
        self.voice_player.setSource(QUrl())
        self._say("正在听这段声音，大约十几秒…")
        worker = VoiceSampleWorker(self.characters[char_id], files, add, throw_away)
        worker.ready.connect(self._on_voice_ready)
        self._run_thread(worker)

    def _on_voice_ready(self, char_id: str, problem: str, notes: list) -> None:
        self._voice_busy = False
        char = self.characters.get(char_id)
        if char is None:
            return
        done = f"{char.name}：声音加好了，导出时会一起换"
        self._say(problem or "。".join([done, *notes]), warn=bool(problem or notes))
        self._refresh_characters()
        self._refresh_actions()

    def _hear(self, path: Optional[str]) -> None:
        if path and os.path.isfile(path):
            self.voice_player.setSource(QUrl())  # same file name after a change: force a reload
            self.voice_player.setSource(QUrl.fromLocalFile(path))
            self.voice_player.play()

    def _hear_new_voice(self) -> None:
        if self.media is None or self.media.is_image or self._voice_busy or self._rendering():
            return
        start = max(0.0, min(self.timeline.position, self.media.duration - 8.0))
        length = min(8.0, self.media.duration - start)
        plan = self._plan()
        spans = fc_voice.plan_spans(plan.characters, plan.segments, plan.default_char_id, plan.rules, start, start + length)
        if not spans:
            self._say("这几秒没有要换的声音，把播放头挪到有声音的角色那段", warn=True)
            return
        self._stop_movie()
        self._voice_busy = True
        self._refresh_actions()
        self._say("正在换这 8 秒的声音，大约二十秒…")
        self._hear_worker = VoicePreviewWorker(self.media.path, spans, start, length)
        self._hear_worker.ready.connect(self._on_new_voice)
        self._run_thread(self._hear_worker)

    def _on_new_voice(self, path: str, problem: str) -> None:
        self._voice_busy = False
        self._refresh_actions()
        self._say(problem or "正在放换好的声音", warn=bool(problem))
        if self._heard and os.path.isfile(self._heard):
            self.voice_player.setSource(QUrl())
            os.remove(self._heard)
        self._heard = path
        self._hear(path)

    def _drop_voice(self, char_id: str) -> None:
        self.voice_player.setSource(QUrl())
        store.clear_voice(self.characters[char_id])
        self._refresh_characters()
        self._refresh_actions()

    def _on_voice_toggled(self, _on: bool) -> None:
        self._save_timer.start()
        self._refresh_actions()

    def _voice_state(self):
        """(can the checkbox do anything, what to tell the user)"""
        if not any(c.voice_path for c in self.characters.values()):
            return False, "先在左边点「给 TA 加声音」"
        if self.media is None or self.media.is_image:
            return True, ""
        if not self.media.info.get("audio_codecs"):
            return False, "这段视频没有声音"
        if not self.chk_audio.isChecked():
            return False, "「保留声音」关着，声音不会导出"
        plan = self._plan()
        if not fc_voice.plan_spans(plan.characters, plan.segments, plan.default_char_id, plan.rules,
                                   0.0, self.media.duration):
            picked = plan.rules and not any(r.follow_timeline for r in plan.rules)
            return False, "分不清是谁在说话，这次保留原声" if picked else "现在用的角色还没有声音"
        return True, "这一段谁说话都会换；没加声音的角色保留原声" if self.chk_voice.isChecked() else ""

    def _rename(self, char_id: str) -> None:
        char = self.characters[char_id]
        name, ok = QInputDialog.getText(self, "改名", "新名字", text=char.name)
        if ok and name.strip():
            char.name = name.strip()
            store.save_character(char)
            self._refresh_all()

    def _delete_character(self, char_id: str) -> None:
        char = self.characters[char_id]
        box = QMessageBox(self)
        box.setText(f"删除「{char.name}」？")
        box.setInformativeText("只删这里保存的副本，你原来的照片不受影响。")
        yes = box.addButton("删除", QMessageBox.ButtonRole.DestructiveRole)
        box.addButton("取消", QMessageBox.ButtonRole.RejectRole)
        box.exec()
        if box.clickedButton() is not yes:
            return
        self.characters.pop(char_id)
        store.delete_character(char_id)
        fallback = next(iter(self.characters), None)
        for segment in self.segments:
            if segment.character_id == char_id:
                segment.character_id = fallback if len(self.segments) == 1 else None
        self.rules = [r for r in self.rules if r.character_id != char_id]
        self._refresh_all()
        self._save_prefs()
        self._configure_camera()
        self._request_preview(True)

    # ── Media ────────────────────────────────────────────────────────────

    def _pick_media(self) -> None:
        if self.centre.currentIndex() == 1 or self._rendering():
            return
        path, _ = QFileDialog.getOpenFileName(self, "选择视频或图片", "", MEDIA_FILTER)
        if path:
            self._open_media(path)

    def _open_media(self, path: str) -> None:
        if self._rendering():
            self._say("正在导出，等它完成再换素材", warn=True)
            return
        if self.centre.currentIndex() == 1:
            return
        self._stop_movie()
        self.centre.setCurrentWidget(self.work)
        self.stage.set_busy("正在打开…")
        probe = ProbeWorker(path, os.path.splitext(path)[1].lower() in IMAGE_EXTS)
        probe.ready.connect(self._on_media)
        self._run_thread(probe)

    def _run_thread(self, thread) -> None:
        self._threads.append(thread)
        thread.finished.connect(lambda: self._threads.remove(thread) if thread in self._threads else None)
        thread.start()

    def _on_media(self, media: Media) -> None:
        self.stage.set_busy("")
        if not media.info["width"] or (not media.is_image and media.duration <= 0):
            self._say(f"打不开 {os.path.basename(media.path)}，换成 mp4 或 mov 试试", warn=True)
            if self.media is None:
                QMessageBox.information(self, "打不开", f"{os.path.basename(media.path)} 打不开，换成 mp4 或 mov 试试。")
                self.centre.setCurrentWidget(self.home)
            return
        keep = self._active_id()
        self.media, self.result, self.rules = media, None, []
        self.segments = [TimelineSegment(0.0, 0.0, keep)]
        self.stage.clear()
        self.closeup.clear()
        self.preset.set_pictures({})
        self.done_row.hide()
        self.lbl_progress.hide()
        name = os.path.basename(media.path)
        self.lbl_media.setText(self.lbl_media.fontMetrics().elidedText(name, Qt.TextElideMode.ElideMiddle, 220))
        self.lbl_media.setToolTip(media.path)
        detail = f"{media.info['width']}×{media.info['height']}"
        if not media.is_image:
            detail += f" · {media.fps:.4g} 帧 · {fmt_time(media.duration)}"
            detail += " · HDR 会转成普通色彩" if media.info["hdr"] else ""
        self.lbl_detail.setText(detail)
        self.timeline.set_media(media.duration)
        self.lbl_time.setText(fmt_time(0))
        self.lbl_total.setText(f"/ {fmt_time(media.duration)}")
        self._new_media = True
        if not media.is_image:
            strip = StripWorker(media)
            strip.ready.connect(lambda path, images: self.media and self.media.path == path
                                and self.timeline.set_strip(images))
            strip.wave.connect(lambda path, levels: self.media and self.media.path == path
                               and self.timeline.set_wave(levels))
            self._run_thread(strip)
        self._say("" if self.characters else "左边新建一个角色，就能看到效果")
        self._refresh_all()
        self._request_preview(True)

    # ── Preview ──────────────────────────────────────────────────────────

    def _plan(self) -> Plan:
        ordered = self.segments
        for i, segment in enumerate(ordered):
            segment.end_sec = ordered[i + 1].start_sec if i + 1 < len(ordered) else 0.0
        return Plan(self.characters, ordered if len(ordered) > 1 else [], ordered[0].character_id,
                    self.rules, self._settings(), self.chk_voice.isChecked()).copy()

    def _request_preview(self, swap: bool) -> None:
        if self.media is None or self._rendering():
            return
        self._token += 1
        if swap:
            self.stage.set_busy("正在算效果…")
        self.worker.request_preview(PreviewRequest(
            self.media, 0.0 if self.media.is_image else self.timeline.position, self._plan(), swap, self._token))

    def _on_frame(self, result: PreviewResult) -> None:
        if self.media is None or self._rendering():
            return
        if self._new_media:
            self._new_media = False
            self.backdrop.show_picture(result.frame)
            self._remember(self.media.path, result.frame)
        same = self.result is not None and self.result.sec == result.sec and self.stage._original is not None
        if not same:
            self.result = None
            self.stage.set_original(result.frame)
        elif result.token != self._token:
            return

    def _on_preview(self, result: PreviewResult) -> None:
        if result.token != self._token or self._rendering():
            return
        self.result = result
        self.stage.set_busy("")
        self._show_boxes()
        self._show_closeup()
        if not result.faces:
            self._say("这一帧没找到人脸，拖一下时间轴看别的地方")
        elif len(result.faces) > 1 and not self.rules:
            self._say(f"画面里有 {len(result.faces)} 个人，默认换最大的那张脸。想换别人，直接点 TA 的脸")
        elif result.swapped is not None or self.message.objectName() == "muted":
            self._say(self._rule_text())
        self._refresh_actions()

    def _show_closeup(self) -> None:
        result, char, bbox = self.result, self.characters.get(self._active_id() or ""), None
        for obs, match in zip(result.faces, result.matches):
            if self.rules and 0 <= match.rule < len(self.rules):
                chosen = self.rules[match.rule]
                char = char if chosen.follow_timeline else self.characters.get(chosen.character_id or "")
                bbox = obs.bbox
                break
            if match.primary and not self.rules:
                bbox = obs.bbox
                break
        if bbox is None and result.faces:
            bbox = result.faces[0].bbox
        self.closeup.show_faces(char.thumb_bgr if char else None, result.frame, result.swapped, bbox, result.likeness)

    def _rule_text(self) -> str:
        return f"按人指定了 {len(self.rules)} 个人，其他人保持原脸" if self.rules else ""

    def _show_boxes(self) -> None:
        result = self.result
        if result is None:
            return
        boxes, focus = [], None
        for obs, match in zip(result.faces, result.matches):
            label, tint = "", "#FFFFFF"
            if match.rule >= 0 and match.rule < len(self.rules):
                r = self.rules[match.rule]
                cid = self._active_id() if r.follow_timeline else r.character_id
                label, tint = self._name(cid), self._tint(cid)
            elif match.primary and not self.rules:
                cid = self._active_id()
                label, tint = self._name(cid), self._tint(cid)
            if focus is None or label:
                focus = obs.bbox if (focus is None or match.primary or match.rule >= 0) else focus
            boxes.append((obs.bbox, label, tint))
        self.stage.set_result(result.swapped, boxes, focus)

    def _on_worker_failed(self, text: str) -> None:
        self.stage.set_busy("")
        self._say(text, warn=True)

    def _show_original(self, on: bool) -> None:
        self.stage.show_original = on
        self.stage.update()

    def _on_zoom(self, on: bool) -> None:
        self.stage.zoomed = on
        self.stage.update()

    def _on_compare(self, on: bool) -> None:
        self.stage.compare = on
        self.stage.update()

    # ── Choosing people in the picture ───────────────────────────────────

    def _on_face_clicked(self, index: int, pos) -> None:
        if self.result is None or self._rendering() or index >= len(self.result.faces):
            return
        if not self.characters:
            self._add_character()
            return
        result, match = self.result, self.result.matches[index]
        current = self.rules[match.rule] if 0 <= match.rule < len(self.rules) else None

        def assign(char_id: Optional[str], follow: bool = False) -> None:
            if current is not None:
                current.character_id, current.follow_timeline = char_id, follow
            else:
                embedding = self.engine.embed_face(result.frame, result.faces[index])
                if embedding is None:
                    self._say("这张脸太糊了，拖到清楚一点的画面再点", warn=True)
                    return
                self.rules.append(PersonRule(embedding, char_id, follow))
            self._refresh_all()
            self._say(self._rule_text())
            self._request_preview(True)

        def forget() -> None:
            self.rules.remove(current)
            self._refresh_all()
            self._request_preview(True)

        menu = QMenu(self)
        title = menu.addAction("这个人换成")
        title.setEnabled(False)
        for char in self.characters.values():
            action = menu.addAction(char.name, lambda cid=char.id: assign(cid))
            action.setCheckable(True)
            action.setChecked(bool(current and not current.follow_timeline and current.character_id == char.id))
        menu.addSeparator()
        if len(self.segments) > 1:
            menu.addAction("跟着时间轴换", lambda: assign(None, True))
        menu.addAction("保持原脸", lambda: assign(None))
        if current is not None:
            menu.addAction("不再单独指定", forget)
        menu.exec(pos)

    def _clear_rules(self) -> None:
        self.rules = []
        self._refresh_all()
        self._say("")
        self._request_preview(True)

    # ── Timeline ─────────────────────────────────────────────────────────

    def _refresh_all(self) -> None:
        self._refresh_characters()
        self._refresh_timeline()
        self._refresh_actions()

    def _refresh_timeline(self) -> None:
        if self.media is None or self.media.is_image:
            self.timeline.set_blocks([])
            return
        blocks = []
        for i, segment in enumerate(self.segments):
            end = self.segments[i + 1].start_sec if i + 1 < len(self.segments) else self.media.duration
            blocks.append((segment.start_sec, end, self._name(segment.character_id), self._tint(segment.character_id)))
        self.timeline.set_blocks(blocks)

    def _on_scrub(self, sec: float) -> None:
        self._stop_movie()
        self.lbl_time.setText(fmt_time(sec))
        self._request_preview(False)

    def _seek(self, sec: float) -> None:
        if self.media is None or self.media.is_image:
            return
        self._stop_movie()
        self.timeline.set_position(sec)
        self.lbl_time.setText(fmt_time(self.timeline.position))
        if self._active_id() != self._shown_active:
            self._refresh_characters()
        self._refresh_actions()
        self._request_preview(True)

    def _step(self, direction: int, second: bool = False) -> None:
        if self.media is None or self.media.is_image or self.centre.currentIndex() != 0:
            return
        shift = second or bool(QApplication.keyboardModifiers() & Qt.KeyboardModifier.ShiftModifier)
        self._seek(self.timeline.position + direction * (1.0 if shift else 1.0 / self.media.fps))

    def _split_here(self) -> None:
        if not self.btn_split.isEnabled() or self.centre.currentIndex() != 0:
            return
        index = self._active_segment()
        self.segments.insert(index + 1, TimelineSegment(
            self.timeline.position, 0.0, self.segments[index].character_id))
        self._refresh_all()
        self._say("切好了。点左边的角色，这一段就换成 TA；边界可以拖，右键能删")

    def _on_segment_moved(self, index: int, sec: float) -> None:
        if 0 < index < len(self.segments):
            self.segments[index].start_sec = sec
            self._refresh_all()
            self._seek(sec)

    def _on_segment_menu(self, index: int, pos) -> None:
        if not 0 <= index < len(self.segments):
            return
        menu = QMenu(self)
        for char in self.characters.values():
            menu.addAction(f"换成 {char.name}", lambda cid=char.id: self._set_segment(index, cid))
        menu.addAction("这一段用原脸", lambda: self._set_segment(index, None))
        if len(self.segments) > 1:
            menu.addSeparator()
            menu.addAction("删除这一段", lambda: self._remove_segment(index))
        menu.exec(pos)

    def _set_segment(self, index: int, char_id: Optional[str]) -> None:
        self.segments[index].character_id = char_id
        self._refresh_all()
        self._request_preview(True)

    def _remove_segment(self, index: int) -> None:
        self.segments.pop(index)
        self.segments[0].start_sec = 0.0
        self._refresh_all()
        self._request_preview(True)

    # ── Rendering ────────────────────────────────────────────────────────

    def _rendering(self) -> bool:
        return self.render is not None

    def _will_swap(self) -> bool:
        ids = [s.character_id for s in self.segments]
        if self.rules:
            follow = any(r.follow_timeline for r in self.rules)
            ids = [r.character_id for r in self.rules if not r.follow_timeline] + (ids if follow else [])
        return any(i in self.characters for i in ids if i)

    def _refresh_actions(self) -> None:
        busy, media = self._rendering(), self.media
        video = media is not None and not media.is_image
        ready = media is not None and self._will_swap()
        self.transport.setVisible(video)
        self.btn_clear_rules.setVisible(bool(self.rules) and not busy)
        for widget in (self.btn_prev, self.btn_next, self.timeline, self.btn_play_source):
            widget.setEnabled(video and not busy)
        self.btn_original.setEnabled(self.result is not None and self.result.swapped is not None)
        inside = video and all(abs(s.start_sec - self.timeline.position) > 0.15 for s in self.segments)
        self.btn_split.setEnabled(inside and not busy and bool(self.characters)
                                  and self.timeline.position < media.duration - 0.15)
        self.btn_sample.setEnabled(video and ready and not busy)
        self.btn_open.setEnabled(not busy)
        self.btn_open.setVisible(media is not None and self.centre.currentIndex() == 0)
        self.btn_compare.setEnabled(media is not None)
        self.btn_zoom.setEnabled(media is not None)
        self.btn_export.setEnabled(busy or ready)
        label = "停止" if busy else ("导出图片" if media and media.is_image else "导出成片")
        self.btn_export.setText(label)
        usable, hint = self._voice_state()
        self.chk_voice.setEnabled(usable and not busy)
        self.btn_hear_new.setVisible(usable and self.media is not None and not self.media.is_image)
        self.btn_hear_new.setEnabled(not busy and not self._voice_busy and self.chk_voice.isChecked())
        self.lbl_voice.setText(hint)
        self.lbl_voice.setVisible(bool(hint))

    def _show_output_dir(self) -> None:
        shown = self.output_dir.replace(os.path.expanduser("~"), "~", 1)
        self.btn_dir.setText(self.btn_dir.fontMetrics().elidedText(f"存到 {shown}", Qt.TextElideMode.ElideMiddle, 270))
        self.btn_dir.setToolTip(f"{self.output_dir}\n点一下换位置")

    def _pick_output_dir(self) -> None:
        start = self.output_dir if os.path.isdir(self.output_dir) else os.path.expanduser("~/Movies")
        folder = QFileDialog.getExistingDirectory(self, "成片存到哪里", start)
        if folder:
            self.output_dir = folder
            self._show_output_dir()
            self._save_timer.start()

    def _output_path(self) -> str:
        stem = os.path.splitext(os.path.basename(self.media.path))[0]
        ids = [r.character_id for r in self.rules] or [s.character_id for s in self.segments]
        names = list(dict.fromkeys(self._name(i) for i in ids if i in self.characters)) or ["换脸"]
        who = "+".join(names[:3]) + ("等" if len(names) > 3 else "")
        base = re.sub(r'[/:\\\0]', "_", f"{stem}_{who}_{datetime.now():%m%d-%H%M%S}")
        return os.path.join(self.output_dir, base + (".png" if self.media.is_image else ".mp4"))

    def _on_export_clicked(self) -> None:
        if self.centre.currentIndex() != 0:
            return
        if self._rendering():
            self.render.cancel()
            self.btn_export.setEnabled(False)
            self.lbl_progress.setText("正在停下来…")
            return
        if not self.btn_export.isEnabled():
            return
        try:
            os.makedirs(self.output_dir, exist_ok=True)
        except OSError:
            self._say("这个位置存不了，换个文件夹", warn=True)
            return
        self._start_render(self._output_path(), sample=False)

    def _render_sample(self) -> None:
        if not self.btn_sample.isEnabled():
            return
        start = min(self.timeline.position, max(0.0, self.media.duration - 0.5))
        self._start_render(os.path.join(tempfile.gettempdir(), f"facecraft_sample_{uuid.uuid4().hex[:8]}.mp4"),
                           sample=True, start=start, end=start + SAMPLE_SECONDS)

    def _start_render(self, path: str, sample: bool, start: float = 0.0, end: Optional[float] = None) -> None:
        self._stop_movie()
        self._stop_camera()
        self._token += 1  # late previews must not paint over the render
        self.render_is_sample = sample
        self.render = RenderWorker(self.engine, self.media, path, self._plan(), start, end)
        self.render.progress.connect(self._on_progress)
        self.render.done.connect(self._on_render_done)
        self.render.voiceProgress.connect(self._on_voice_progress)
        self.done_row.hide()
        self.progress.setRange(0, 0)
        self.progress.show()
        self.lbl_progress.setText("正在准备模型…")
        self.lbl_progress.show()
        self.stage.set_busy("正在渲染试看…" if sample else "")
        self._refresh_actions()
        self.render.start()

    def _on_progress(self, current: int, total: int, speed: float, preview, name: str) -> None:
        self.progress.setRange(0, total)
        self.progress.setValue(current)
        left = max(0, total - current) / max(speed, 0.01)
        eta = f"{int(left // 60)} 分 {int(left % 60)} 秒" if left >= 60 else f"{int(left) + 1} 秒"
        self.lbl_progress.setText(f"{current * 100 // max(total, 1)}% · 还要约 {eta}\n每秒 {speed:.1f} 帧 · 这一段：{name}")
        if preview is not None:
            self.stage.set_live(preview)

    def _on_voice_progress(self, share: float, text: str) -> None:
        self.progress.setRange(0, 1000)
        self.progress.setValue(int(share * 1000))
        self.lbl_progress.setText(f"第 1 步：{text} {share:.0%}\n接着换脸")
        if self.render_is_sample:
            self.stage.set_busy(f"{text}…")

    def _on_render_done(self, ok: bool, message: str, path: str) -> None:
        self.render.wait()
        self.render = None
        self.progress.hide()
        self.stage.set_busy("")
        self.result = None
        if ok and self.render_is_sample:
            self._drop_sample()
            self.sample_path = path
            self.lbl_progress.hide()
            self._play(path, loop=True)
        elif ok:
            self.last_output = path
            self.lbl_progress.setText(message)
            self.done_row.show()
            self.btn_play.setVisible(path.endswith(".mp4"))
        else:
            self.lbl_progress.setText(message)
        self._refresh_actions()
        self._request_preview(True)

    # ── Playback inside the stage ────────────────────────────────────────

    def _play(self, path: Optional[str], loop: bool) -> None:
        if self.stage.playing:
            self._stop_movie()
        if not path or not os.path.isfile(path):
            self._say("文件不在了", warn=True)
            return
        self.player.setSource(QUrl.fromLocalFile(path))
        self.player.setLoops(QMediaPlayer.Loops.Infinite if loop else 1)
        self.stage.playing = True
        self._show_play_state()
        self.player.play()
        self._say("正在播放原片，点画面或按空格停下" if self._playing_source else "正在播放换好的，点画面或按空格停下")

    def _toggle_source(self) -> None:
        """Play the original from the playhead; the playhead follows and stays where it stops."""
        if self.stage.playing:
            self._stop_movie()
        elif self.btn_play_source.isEnabled() and self.media is not None and not self.media.is_image:
            near_end = self.timeline.position > self.media.duration - 0.2
            self._start_at = 0 if near_end else int(self.timeline.position * 1000)
            self._playing_source = True
            self._play(self.media.path, loop=False)

    def _show_play_state(self) -> None:
        name = "pause" if self.stage.playing else "play"
        self.btn_play_source.setIcon(theme.icon(name, "onPrimary"))

    def _on_player_position(self, ms: int) -> None:
        if self._playing_source and self.stage.playing and ms > 0:
            self.timeline.set_position(ms / 1000.0)
            self.lbl_time.setText(fmt_time(self.timeline.position))

    def _on_movie_frame(self, frame) -> None:
        if self.stage.playing and frame.isValid():
            self.stage.set_movie_frame(frame.toImage())

    def _on_player_status(self, status) -> None:
        if status == QMediaPlayer.MediaStatus.LoadedMedia and self._playing_source and self._start_at:
            self.player.setPosition(self._start_at)
        elif status in (QMediaPlayer.MediaStatus.EndOfMedia, QMediaPlayer.MediaStatus.InvalidMedia):
            self._stop_movie()

    def _stop_movie(self) -> None:
        if not self.stage.playing:
            return
        source, self._playing_source = self._playing_source, False
        self.stage.set_movie_frame(None)
        self.player.stop()
        self.player.setSource(QUrl())
        self._show_play_state()
        self._say(self._rule_text())
        if source:
            self._seek(self.timeline.position)

    def _drop_sample(self) -> None:
        if self.sample_path and os.path.isfile(self.sample_path):
            os.remove(self.sample_path)
        self.sample_path = None

    # ── Camera ───────────────────────────────────────────────────────────

    def _on_mode(self, key: str) -> None:
        camera = key == "camera"
        if camera and self._rendering():
            self.mode.select("studio")
            self._say("正在导出，等它完成再开摄像头", warn=True)
            return
        self._stop_movie()
        if not camera:
            self._stop_camera()
        self.centre.setCurrentIndex(1 if camera else (0 if self.media else 2))
        self.inspector.setCurrentIndex(1 if camera else 0)
        self.export_box.setVisible(not camera)
        self.lbl_media.setVisible(not camera)
        self.lbl_detail.setVisible(not camera)
        self._refresh_actions()
        if not camera:
            self.backdrop.show_picture(self.result.frame if self.result is not None else None)
        elif not self.camera_indices:
            names = self._camera_names = _CameraNames()
            names.ready.connect(self._on_camera_names)
            threading.Thread(target=lambda: names.ready.emit(*list_macos_cameras()), daemon=True).start()

    def _on_camera_names(self, indices, names) -> None:
        self.camera_indices = list(indices)
        self.cb_camera.clear()
        self.cb_camera.addItems([re.sub(r" \(Camera \d+\)$", "", n) for n in names])

    def _live_settings(self, key: str) -> RenderSettings:
        return RenderSettings(enhancer="None", color_match=self.s_live_color.value() / 100.0, **LIVE_LOOKS[key])

    def _configure_camera(self, *_args) -> None:
        if self.camera is not None:
            key = "fine" if self.live_look.buttons["fine"].isChecked() else "smooth"
            char = self.characters.get(self._active_id() or "")
            self.camera.configure(char, self._live_settings(key), self.chk_mirror.isChecked())

    def _toggle_camera(self) -> None:
        if self.camera is not None:
            self._stop_camera()
            return
        index = self.cb_camera.currentIndex()
        self.camera = CameraWorker(self.engine, self.camera_indices[index] if 0 <= index < len(self.camera_indices) else 0)
        self._configure_camera()
        self.camera.frameReady.connect(self._on_live_frame)
        self.camera.error.connect(self._on_camera_error)
        self.camera.snapped.connect(self._on_snapped)
        self.camera.recorded.connect(self._on_recorded)
        self._live_count, self._live_note = 0, ""
        self.camera.start()
        self.cb_camera.setEnabled(False)
        self.live_bar.show()
        self.live.set_busy("正在打开摄像头…")

    def _stop_camera(self) -> None:
        if self.camera is None:
            return
        camera, self.camera = self.camera, None
        camera.stop()
        camera.wait(20000)
        self.recording_path = ""
        self.btn_record.setText("录一段")
        self.cb_camera.setEnabled(True)
        self.live_bar.hide()
        self.live.set_busy("")
        self.lbl_live.setText("")
        self.live.clear()

    def _on_live_frame(self, frame, fps: float, delay: float) -> None:
        if self.camera is None:
            return
        self.live.set_busy("● 正在录" if self.recording_path else "")
        self.live.set_live(frame)
        if self._live_count % 45 == 0:
            self.backdrop.show_picture(frame, fade=self._live_count > 0)
        self._live_count += 1
        if self._live_count % 8 == 0:
            self.lbl_live.setText(self._live_note or f"每秒 {fps:.0f} 帧 · 延迟 {delay:.0f} 毫秒")

    def _on_camera_error(self, text: str) -> None:
        self._stop_camera()
        self.lbl_live.setText(text)

    def _capture_path(self, ext: str) -> str:
        os.makedirs(self.output_dir, exist_ok=True)
        return os.path.join(self.output_dir, f"摄像头_{datetime.now():%m%d-%H%M%S}{ext}")

    def _snap(self) -> None:
        if self.camera is None:
            return
        try:
            path = self._capture_path(".png")
        except OSError:
            self._live_note = "存不了，先到「视频 / 图片」里换个文件夹"
            return
        settings = look_settings("natural", "None")
        settings.color_match = self.s_live_color.value() / 100.0
        self.camera.snap(path, settings)
        self._live_note = "正在存照片…"

    def _on_snapped(self, path: str) -> None:
        self._live_note = f"照片存好了：{path.replace(os.path.expanduser('~'), '~', 1)}" if path else "照片没存成功"
        QTimer.singleShot(5000, lambda: setattr(self, "_live_note", ""))

    def _toggle_recording(self) -> None:
        if self.camera is None:
            return
        if self.recording_path:
            self.btn_record.setEnabled(False)
            self._live_note = "正在存这一段…"
            threading.Thread(target=self.camera.stop_recording, daemon=True).start()
            return
        try:
            self.recording_path = self._capture_path("_原片.mp4")
        except OSError:
            self._live_note = "存不了，先到「视频 / 图片」里换个文件夹"
            return
        self.camera.start_recording(self.recording_path)
        self.btn_record.setText("停下，去导出")

    def _on_recorded(self, path: str, sound: bool) -> None:
        self.recording_path = ""
        self.btn_record.setText("录一段")
        self.btn_record.setEnabled(True)
        self._live_note = ""
        if self.camera is None:
            return  # the camera was closed instead; the film is in the output folder
        if not path:
            self._live_note = "这一段没录成功，再试一次"
            return
        self.mode.select("studio")
        self._on_mode("studio")
        self._open_media(path)
        if not sound:
            QMessageBox.information(self, "这一段没有声音", "麦克风没打开，只录到了画面。\n要录声音，到「系统设置 → 隐私与安全性 → 麦克风」里允许后再录。")

    # ── Closing ──────────────────────────────────────────────────────────

    def closeEvent(self, event) -> None:
        if self._rendering():
            box = QMessageBox(self)
            box.setText("还在导出，要停下来退出吗？")
            quit_button = box.addButton("停止并退出", QMessageBox.ButtonRole.DestructiveRole)
            box.addButton("继续导出", QMessageBox.ButtonRole.RejectRole)
            box.exec()
            if box.clickedButton() is not quit_button:
                event.ignore()
                return
            if self.render is not None:
                self.render.cancel()
                self.render.wait(15000)
        self._stop_camera()
        self.player.stop()
        self._drop_sample()
        self._save_prefs()
        self.worker.quit_soon()
        self.worker.wait(10000)
        self.voice_player.setSource(QUrl())
        for thread in list(self._threads):
            if hasattr(thread, "stop_event"):
                thread.stop_event.set()
            thread.requestInterruption()
            thread.wait(5000)
        if self._heard and os.path.isfile(self._heard):
            os.remove(self._heard)
        event.accept()


def main() -> None:
    app = QApplication(sys.argv)
    app.setApplicationName("换脸工坊")
    theme.apply_scheme(app)
    window = FaceCraftWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
