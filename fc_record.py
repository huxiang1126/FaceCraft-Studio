"""A small window to record a voice sample, with a text to read and a level meter."""

from __future__ import annotations

import os
import tempfile
import wave
from typing import Optional

import numpy as np
from PySide6.QtCore import QTimer, Qt
from PySide6.QtGui import QColor, QPainter
from PySide6.QtMultimedia import QAudioFormat, QAudioSource, QMediaDevices
from PySide6.QtWidgets import QCheckBox, QDialog, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

SCRIPT = ("今天天气不错，我想跟你聊聊最近发生的事。\n"
          "前几天路过一家小店，老板一边擦杯子一边哼歌，看见我就笑了。\n"
          "你猜怎么着？他居然还记得我喜欢喝什么！\n"
          "有些事说大不大，可心里会暖很久，对吧？")
BEST, LIMIT = 15.0, 60.0


class LevelMeter(QWidget):
    def __init__(self):
        super().__init__()
        self.setFixedHeight(10)
        self.level = 0.0

    def push(self, level: float) -> None:
        self.level = max(level, self.level * 0.8)
        self.update()

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(128, 134, 148, 70))
        p.drawRoundedRect(self.rect(), 5, 5)
        share = min(1.0, max(0.0, (20 * np.log10(self.level + 1e-6) + 55) / 55))
        p.setBrush(QColor("#FF453A") if self.level > 0.95 else QColor("#30D158"))
        p.drawRoundedRect(0, 0, int(self.width() * share), 10, 5, 5)


class RecordDialog(QDialog):
    """`path` holds the recording after the dialog was accepted."""

    def __init__(self, name: str, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"给「{name}」录一段声音")
        self.setMinimumWidth(460)
        self.path = ""
        self._data = bytearray()
        self._source: Optional[QAudioSource] = None
        self._device = None
        box = QVBoxLayout(self)
        box.setContentsMargins(24, 22, 24, 20)
        box.setSpacing(12)
        tip = QLabel("找个安静的地方，照着念就行，也可以随便说。语气自然一点，录 15 秒以上更像。")
        tip.setObjectName("muted")
        tip.setWordWrap(True)
        script = QLabel(SCRIPT)
        script.setWordWrap(True)
        script.setStyleSheet("font-size: 16px;")
        self.meter = LevelMeter()
        self.status = QLabel("点「开始录」")
        self.status.setObjectName("muted")
        self.status.setWordWrap(True)
        self.consent = QCheckBox("这是我本人的声音，或者对方同意我用")
        self.consent.toggled.connect(self._refresh)
        row = QHBoxLayout()
        self.btn_record = QPushButton("开始录")
        self.btn_record.clicked.connect(self._toggle)
        self.btn_use = QPushButton("就用这段")
        self.btn_use.setObjectName("primary")
        self.btn_use.clicked.connect(self._use)
        row.addWidget(self.btn_record)
        row.addStretch(1)
        row.addWidget(self.btn_use)
        for item in (tip, script, self.meter, self.status, self.consent):
            box.addWidget(item)
        box.addLayout(row)
        self._timer = QTimer(self)
        self._timer.setInterval(60)
        self._timer.timeout.connect(self._tick)
        self._refresh()

    @property
    def seconds(self) -> float:
        return len(self._data) / 2 / 48000

    def _refresh(self) -> None:
        recording = self._source is not None
        self.btn_record.setText("停" if recording else ("重录" if self._data else "开始录"))
        self.btn_use.setEnabled(not recording and self.seconds >= 5.0 and self.consent.isChecked())

    def _toggle(self) -> None:
        if self._source is not None:
            self._stop()
            return
        device = QMediaDevices.defaultAudioInput()
        if device.isNull():
            self.status.setText("没找到麦克风")
            return
        spec = QAudioFormat()
        spec.setSampleRate(48000)
        spec.setChannelCount(1)
        spec.setSampleFormat(QAudioFormat.SampleFormat.Int16)
        self._data = bytearray()
        self._source = QAudioSource(device, spec, self)
        self._device = self._source.start()
        self._timer.start()
        self._refresh()

    def _tick(self) -> None:
        if self._device is None:
            return
        self.take(bytes(self._device.readAll()))
        if self.seconds >= LIMIT:
            self._stop()

    def take(self, chunk: bytes) -> None:
        self._data += chunk[:len(chunk) // 2 * 2]
        if chunk:
            self.meter.push(float(np.abs(np.frombuffer(chunk[:len(chunk) // 2 * 2], np.int16)).max(initial=0)) / 32768)
        more = "，够了，可以停了" if self.seconds >= BEST else ""
        self.status.setText(f"正在录 {self.seconds:.0f} 秒{more}")

    def _stop(self) -> None:
        self._timer.stop()
        if self._source is not None:
            self._source.stop()
            self._source.deleteLater()
        self._source = self._device = None
        loud = float(np.abs(np.frombuffer(bytes(self._data), np.int16).astype(np.float32)).max(initial=0)) / 32768
        if self.seconds < 0.5 or loud < 0.003:
            self._data = bytearray()
            self.status.setText("没录到声音。去「系统设置 → 隐私与安全性 → 麦克风」，把换脸工坊打开，再重开软件")
        elif self.seconds < 5:
            self.status.setText(f"只有 {self.seconds:.0f} 秒，太短了，重录一段")
        else:
            self.status.setText(f"录好了，{self.seconds:.0f} 秒" + ("。有破音，离麦克风远一点再录一次更好" if loud > 0.985 else ""))
        self._refresh()

    def _use(self) -> None:
        handle, self.path = tempfile.mkstemp(prefix="facecraft_rec_", suffix=".wav")
        os.close(handle)
        with wave.open(self.path, "wb") as out:
            out.setnchannels(1)
            out.setsampwidth(2)
            out.setframerate(48000)
            out.writeframes(bytes(self._data))
        self.accept()

    def done(self, result: int) -> None:
        if self._source is not None:
            self._stop()
        super().done(result)
