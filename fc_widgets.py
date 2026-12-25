"""Custom widgets: preview stage, visual timeline, character cards, small controls."""

from __future__ import annotations

import os
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QImage, QLinearGradient, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (
    QFrame, QHBoxLayout, QLabel, QPushButton, QSizePolicy, QSlider, QVBoxLayout, QWidget,
)

import fc_theme as theme

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".heic", ".heif")
VIDEO_EXTS = (".mp4", ".mov", ".mkv", ".avi", ".m4v", ".webm")


def fmt_time(sec: float) -> str:
    tenths = int(round(max(0.0, float(sec)) * 10))
    return f"{tenths // 600:02d}:{tenths % 600 / 10:04.1f}"


def to_qimage(bgr: np.ndarray) -> QImage:
    bgr = np.ascontiguousarray(bgr)
    h, w = bgr.shape[:2]
    return QImage(bgr.data, w, h, w * 3, QImage.Format.Format_BGR888).copy()


def avatar(bgr: Optional[np.ndarray], size: int = 40, placeholder: str = "user") -> QPixmap:
    ratio = 2
    pm = QPixmap(size * ratio, size * ratio)
    pm.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pm)
    painter.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
    path = QPainterPath()
    path.addEllipse(0, 0, size * ratio, size * ratio)
    painter.setClipPath(path)
    painter.fillPath(path, theme.color("track"))
    if bgr is not None and bgr.size:
        side = min(bgr.shape[:2])
        y, x = (bgr.shape[0] - side) // 2, (bgr.shape[1] - side) // 2
        square = cv2.resize(bgr[y:y + side, x:x + side], (size * ratio,) * 2, interpolation=cv2.INTER_AREA)
        painter.drawImage(0, 0, to_qimage(square))
    else:
        mark = theme.pixmap(placeholder, theme.current["muted"], size // 2)
        painter.drawPixmap(QRectF(size / 2, size / 2, size, size), mark, QRectF(mark.rect()))
    painter.end()
    pm.setDevicePixelRatio(ratio)
    return pm


def dropped_files(event, exts: Sequence[str]) -> List[str]:
    if not event.mimeData().hasUrls():
        return []
    paths = [u.toLocalFile() for u in event.mimeData().urls() if u.isLocalFile()]
    return [p for p in paths if os.path.splitext(p)[1].lower() in exts]


class Stage(QWidget):
    """Shows original vs. result with a draggable divider, and lets you click on faces."""
    fileDropped = Signal(str)
    openRequested = Signal()
    faceClicked = Signal(int, object)  # index into faces, global position
    stopPlayback = Signal()

    def __init__(self):
        super().__init__()
        self.setAcceptDrops(True)
        self.setMouseTracking(True)
        self.setMinimumSize(420, 300)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.empty_title, self.empty_hint = "把视频或图片拖到这里", "也可以点一下选择文件"
        self.busy_text = ""
        self.badge = ""
        self._original: Optional[QPixmap] = None
        self._swapped: Optional[QPixmap] = None
        self._boxes: List[Tuple[QRectF, str, QColor]] = []
        self._focus: Optional[QRectF] = None
        self._movie: Optional[QImage] = None
        self.playing = False
        self.compare = False
        self.zoomed = False
        self.show_original = False
        self._split = 0.5
        self._dragging = False
        self._hover = -1
        self._drop = False
        self._toolbar: Optional[QWidget] = None

    def clear(self) -> None:
        self._original = self._swapped = self._movie = None
        self._boxes, self._focus = [], None
        self.update()

    def set_original(self, bgr: np.ndarray, keep_result: bool = False) -> None:
        self._original = QPixmap.fromImage(to_qimage(bgr))
        if not keep_result:
            self._swapped, self._boxes = None, []
        self.place_toolbar()
        self.update()

    def set_result(self, swapped: Optional[np.ndarray], boxes, focus: Optional[np.ndarray]) -> None:
        self._swapped = QPixmap.fromImage(to_qimage(swapped)) if swapped is not None else None
        self._boxes = [(QRectF(QPointF(*map(float, b[:2])), QPointF(*map(float, b[2:]))), text, QColor(tint))
                       for b, text, tint in boxes]
        self._focus = (QRectF(QPointF(*map(float, focus[:2])), QPointF(*map(float, focus[2:])))
                       if focus is not None else None)
        self.update()

    def set_live(self, bgr: np.ndarray) -> None:
        self._original, self._swapped = QPixmap.fromImage(to_qimage(bgr)), None
        self._boxes, self._focus = [], None
        self.place_toolbar()
        self.update()

    def set_movie_frame(self, image: Optional[QImage]) -> None:
        self._movie = image
        self.playing = image is not None
        self.update()

    def set_busy(self, text: str) -> None:
        if text != self.busy_text:
            self.busy_text = text
            self.update()

    def set_toolbar(self, bar: QWidget) -> None:
        self._toolbar = bar
        bar.setParent(self)

    def place_toolbar(self) -> None:
        if self._toolbar is not None:
            width = self._toolbar.sizeHint().width()
            bottom = self.height()
            if self._original is not None:  # stay on the picture, whatever its shape
                src = self._source_rect()
                bottom = int(self._target_rect(src.width(), src.height()).bottom())
            self._toolbar.setGeometry((self.width() - width) // 2, bottom - 58, width, 42)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self.place_toolbar()

    # geometry ------------------------------------------------------------

    def _source_rect(self) -> QRectF:
        full = QRectF(0, 0, self._original.width(), self._original.height())
        if not (self.zoomed and self._focus):
            return full
        side = max(self._focus.width(), self._focus.height()) * 1.7
        aspect = max(self.width(), 1) / max(self.height(), 1)
        w, h = (side * aspect, side) if aspect > 1 else (side, side / aspect)
        rect = QRectF(0, 0, min(w, full.width()), min(h, full.height()))
        rect.moveCenter(self._focus.center())
        rect.moveLeft(min(max(rect.left(), 0), full.width() - rect.width()))
        rect.moveTop(min(max(rect.top(), 0), full.height() - rect.height()))
        return rect

    def _target_rect(self, w: float, h: float) -> QRectF:
        scale = min((self.width() - 16) / max(w, 1), (self.height() - 16) / max(h, 1))
        tw, th = w * scale, h * scale
        return QRectF((self.width() - tw) / 2, (self.height() - th) / 2, tw, th)

    @staticmethod
    def _frame_picture(p: QPainter, dst: QRectF) -> None:
        """Soft shadow, then clip everything that follows to rounded corners."""
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(0, 0, 0, 9))
        for spread in range(8, 0, -1):
            p.drawRoundedRect(dst.adjusted(-spread, -spread + 2, spread, spread), 16 + spread, 16 + spread)
        path = QPainterPath()
        path.addRoundedRect(dst, 16, 16)
        p.setClipPath(path)

    def _mapped_boxes(self):
        src = self._source_rect()
        dst = self._target_rect(src.width(), src.height())
        k = dst.width() / max(src.width(), 1)
        for box, text, tint in self._boxes:
            yield QRectF(dst.x() + (box.x() - src.x()) * k, dst.y() + (box.y() - src.y()) * k,
                         box.width() * k, box.height() * k), text, tint

    # painting ------------------------------------------------------------

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        if self._movie is not None:
            dst = self._target_rect(self._movie.width(), self._movie.height())
            self._frame_picture(p, dst)
            p.drawImage(dst, self._movie)
            p.setClipping(False)
        elif self._original is not None:
            self._paint_picture(p)
            p.setClipping(False)
        else:
            self._paint_empty(p)
        if self._drop:
            p.setPen(QPen(theme.color("accent"), 2, Qt.PenStyle.DashLine))
            p.setBrush(QColor(255, 255, 255, 18))
            p.drawRoundedRect(QRectF(self.rect()).adjusted(8, 8, -8, -8), 12, 12)
        if self.badge and not self.busy_text:
            self._pill(p, self.badge, QPointF(self.width() - 14, 14), right=True)
        if self.busy_text:
            self._pill(p, self.busy_text, QPointF(self.width() / 2, 22), centre=True)
        p.end()

    def _paint_picture(self, p: QPainter) -> None:
        src = self._source_rect()
        dst = self._target_rect(src.width(), src.height())
        self._frame_picture(p, dst)
        corner = QPointF(dst.x() + 14, dst.y() + 14)
        if self._swapped is None or self.show_original:
            p.drawPixmap(dst, self._original, src)
            if self.show_original and self._swapped is not None:
                self._pill(p, "原片", corner)
        else:
            p.drawPixmap(dst, self._swapped, src)
            if self.compare:
                x = dst.x() + dst.width() * self._split
                p.save()
                p.setClipRect(QRectF(dst.x(), dst.y(), x - dst.x(), dst.height()), Qt.ClipOperation.IntersectClip)
                p.drawPixmap(dst, self._original, src)
                p.restore()
                p.setPen(QPen(QColor(255, 255, 255, 230), 1.5))
                p.drawLine(QPointF(x, dst.top()), QPointF(x, dst.bottom()))
                p.setBrush(QColor("#FFFFFF"))
                p.setPen(Qt.PenStyle.NoPen)
                p.drawEllipse(QPointF(x, dst.center().y()), 13, 13)
                p.setPen(QPen(QColor("#14161A"), 1.8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
                cy = dst.center().y()
                for s in (-1, 1):
                    p.drawLine(QPointF(x + 3 * s, cy - 4), QPointF(x + 7 * s, cy))
                    p.drawLine(QPointF(x + 7 * s, cy), QPointF(x + 3 * s, cy + 4))
                self._pill(p, "原片", corner)
        many = len(self._boxes) > 1
        for i, (box, text, tint) in enumerate(self._mapped_boxes()):
            if self.show_original or not (many or i == self._hover):
                continue
            strong = i == self._hover
            p.setBrush(QColor(255, 255, 255, 22) if strong else Qt.BrushStyle.NoBrush)
            p.setPen(QPen(tint if text else QColor(255, 255, 255, 150), 2 if strong or text else 1.2))
            p.drawRoundedRect(box, 8, 8)
            label = text or ("点一下，选要换成谁" if strong else "")
            if label:
                self._pill(p, label, QPointF(box.center().x(), box.bottom() + 6), centre=True)

    def _paint_empty(self, p: QPainter) -> None:
        cx, cy = self.width() / 2, self.height() / 2
        p.setPen(QPen(theme.color("edge"), 1.5))
        p.setBrush(theme.color("raised"))
        p.drawRoundedRect(QRectF(self.rect()).adjusted(8, 8, -8, -8), 20, 20)
        p.drawPixmap(QPointF(cx - 24, cy - 84), theme.pixmap("camera", theme.current["muted"], 48))
        font = QFont(self.font())
        for size, weight, tint, y, text in ((24, QFont.Weight.Bold, "text", -20, self.empty_title),
                                            (13, QFont.Weight.Normal, "muted", 20, self.empty_hint)):
            font.setPixelSize(size)
            font.setWeight(weight)
            p.setFont(font)
            p.setPen(theme.color(tint))
            p.drawText(QRectF(0, cy + y, self.width(), 34), Qt.AlignmentFlag.AlignCenter, text)

    def _pill(self, p: QPainter, text: str, at: QPointF, right=False, centre=False) -> None:
        font = QFont(self.font())
        font.setPixelSize(12)
        p.setFont(font)
        width = p.fontMetrics().horizontalAdvance(text) + 20
        x = at.x() - width if right else (at.x() - width / 2 if centre else at.x())
        x = min(max(x, 8), max(8, self.width() - width - 8))
        rect = QRectF(x, min(at.y(), self.height() - 34), width, 26)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(12, 13, 16, 205))
        p.drawRoundedRect(rect, 13, 13)
        p.setPen(QColor("#FFFFFF"))
        p.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)

    # interaction ---------------------------------------------------------

    def _face_at(self, pos: QPointF) -> int:
        if self._original is None or self.playing:
            return -1
        return next((i for i, (box, _, _) in enumerate(self._mapped_boxes()) if box.contains(pos)), -1)

    def _near_divider(self, pos: QPointF) -> bool:
        if not self.compare or self._swapped is None or self.playing or self._original is None:
            return False
        src = self._source_rect()
        dst = self._target_rect(src.width(), src.height())
        return abs(pos.x() - (dst.x() + dst.width() * self._split)) < 14

    def mousePressEvent(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            return
        if self.playing:
            self.stopPlayback.emit()
        elif self._original is None:
            self.openRequested.emit()
        elif self._near_divider(event.position()):
            self._dragging = True
        else:
            index = self._face_at(event.position())
            if index >= 0:
                self.faceClicked.emit(index, event.globalPosition().toPoint())

    def mouseMoveEvent(self, event) -> None:
        pos = event.position()
        if self._dragging:
            src = self._source_rect()
            dst = self._target_rect(src.width(), src.height())
            self._split = min(1.0, max(0.0, (pos.x() - dst.x()) / max(dst.width(), 1)))
            self.update()
            return
        hover = self._face_at(pos)
        if self._near_divider(pos):
            hover = -1
            self.setCursor(Qt.CursorShape.SplitHCursor)
        else:
            clickable = hover >= 0 or self._original is None or self.playing
            self.setCursor(Qt.CursorShape.PointingHandCursor if clickable else Qt.CursorShape.ArrowCursor)
        if hover != self._hover:
            self._hover = hover
            self.update()

    def mouseReleaseEvent(self, _event) -> None:
        self._dragging = False

    def leaveEvent(self, _event) -> None:
        self._hover = -1
        self.update()

    def dragEnterEvent(self, event) -> None:
        if dropped_files(event, IMAGE_EXTS + VIDEO_EXTS):
            event.acceptProposedAction()
            self._drop = True
            self.update()

    def dragLeaveEvent(self, _event) -> None:
        self._drop = False
        self.update()

    def dropEvent(self, event) -> None:
        self._drop = False
        self.update()
        files = dropped_files(event, IMAGE_EXTS + VIDEO_EXTS)
        if files:
            event.acceptProposedAction()
            self.fileDropped.emit(files[0])


class Timeline(QWidget):
    """Ruler, filmstrip, sound and playhead. Coloured blocks show which character is on when."""
    scrubbed = Signal(float)
    released = Signal(float)
    segmentMoved = Signal(int, float)
    segmentMenu = Signal(int, object)

    RULER, FILM, WAVE, BAR, GAP = 18, 52, 24, 30, 5
    STRIP = RULER + FILM + GAP + WAVE  # everything above the character blocks scrubs

    def __init__(self):
        super().__init__()
        self.setFixedHeight(self.STRIP + self.GAP + self.BAR + 2)
        self.setMouseTracking(True)
        self.duration = 0.0
        self.position = 0.0
        self.faces: Dict[str, QPixmap] = {}  # block name -> small round picture
        self._strip: List[QImage] = []
        self._wave: Optional[np.ndarray] = None
        self._blocks: List[Tuple[float, float, str, QColor]] = []
        self._edge = -1
        self._scrubbing = False

    def set_media(self, duration: float) -> None:
        self.duration, self.position, self._strip, self._wave = max(0.0, duration), 0.0, [], None
        self.update()

    def set_strip(self, images) -> None:
        self._strip = [to_qimage(i) for i in images]
        self.update()

    def set_wave(self, levels) -> None:
        self._wave = levels
        self.update()

    def set_blocks(self, blocks) -> None:
        self._blocks = [(a, b, name, QColor(tint)) for a, b, name, tint in blocks]
        self.update()

    def set_position(self, sec: float) -> None:
        self.position = min(max(0.0, sec), self.duration)
        self.update()

    def _x(self, sec: float) -> float:
        return 7 + (self.width() - 14) * (sec / self.duration if self.duration else 0.0)

    def _sec(self, x: float) -> float:
        return min(max(0.0, (x - 7) / max(self.width() - 14, 1)), 1.0) * self.duration

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        if self.duration:
            self._paint_ruler(p)
        self._paint_film(p)
        self._paint_wave(p)
        self._paint_blocks(p)
        if self.duration:
            x = self._x(self.position)
            p.setPen(QPen(QColor(0, 0, 0, 70), 4))
            p.drawLine(QPointF(x, 12), QPointF(x, self.height() - 2))
            p.setPen(QPen(QColor("#FFFFFF"), 2))
            p.drawLine(QPointF(x, 10), QPointF(x, self.height() - 2))
            p.setBrush(theme.color("accent"))
            p.drawEllipse(QPointF(x, 9), 6, 6)
        p.end()

    def _font(self, p: QPainter, size: int, weight=QFont.Weight.Normal) -> None:
        font = QFont(self.font())
        font.setPixelSize(size)
        font.setWeight(weight)
        p.setFont(font)

    def _paint_ruler(self, p: QPainter) -> None:
        self._font(p, 10)
        wide = self.width() - 14
        step = next((s for s in (0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 1800)
                     if s * wide / self.duration >= 64), 3600)
        for i in range(int(self.duration / step + 1e-6) + 1):
            x = self._x(i * step)
            p.setPen(theme.color("faint"))
            p.drawLine(QPointF(x, 10), QPointF(x, 15))
            if x < self.width() - 34:
                sec = i * step
                p.setPen(theme.color("muted"))
                p.drawText(QPointF(x + 5, 12), f"{sec:g} 秒" if self.duration < 60
                           else f"{int(sec) // 60}:{int(sec) % 60:02d}")

    def _paint_film(self, p: QPainter) -> None:
        left, wide = 7.0, self.width() - 14.0
        clip = QPainterPath()
        clip.addRoundedRect(QRectF(left, self.RULER, wide, self.FILM), 10, 10)
        p.fillPath(clip, theme.color("raised"))
        if not self._strip:
            return
        p.save()
        p.setClipPath(clip)
        cell = wide / len(self._strip)
        for i, image in enumerate(self._strip):  # cover-crop each thumbnail into its cell
            scale = max(cell / image.width(), self.FILM / image.height())
            w, h = cell / scale, self.FILM / scale
            p.drawImage(QRectF(left + i * cell, self.RULER, cell + 1, self.FILM), image,
                        QRectF((image.width() - w) / 2, (image.height() - h) * 0.3, w, h))
        p.restore()

    def _paint_wave(self, p: QPainter) -> None:
        left, wide = 7.0, self.width() - 14.0
        middle = self.RULER + self.FILM + self.GAP + self.WAVE / 2
        if self._wave is None or not self.duration:
            p.setPen(theme.color("edge"))
            p.drawLine(QPointF(left, middle), QPointF(left + wide, middle))
            return
        bars = max(1, int(wide // 4))
        p.setPen(Qt.PenStyle.NoPen)
        for i in range(bars):
            a, b = i * len(self._wave) // bars, (i + 1) * len(self._wave) // bars
            sec = (i + 0.5) / bars * self.duration
            tint = next((t for s, e, _, t in self._blocks if s <= sec < e), theme.color("faint"))
            height = max(2.0, float(self._wave[a:max(b, a + 1)].max()) * self.WAVE)
            p.setBrush(tint)
            p.drawRoundedRect(QRectF(left + i * 4, middle - height / 2, 2.5, height), 1.2, 1.2)

    def _paint_blocks(self, p: QPainter) -> None:
        self._font(p, 12, QFont.Weight.DemiBold)
        for start, end, name, tint in self._blocks:
            rect = QRectF(self._x(start) + 1, self.STRIP + self.GAP,
                          max(3.0, self._x(end) - self._x(start) - 2), self.BAR)
            shade = QLinearGradient(rect.topLeft(), rect.bottomLeft())
            shade.setColorAt(0, tint.lighter(114))
            shade.setColorAt(1, tint)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(shade)
            p.drawRoundedRect(rect, 9, 9)
            inner = rect.adjusted(9, 0, -4, 0)
            face = self.faces.get(name)
            if face is not None and rect.width() > 34:
                p.drawPixmap(QPointF(rect.x() + 4, rect.y() + 4), face)
                inner.setLeft(rect.x() + 33)
            p.setPen(QColor("#FFFFFF"))
            if inner.width() > 18:
                text = p.fontMetrics().elidedText(name, Qt.TextElideMode.ElideRight, int(inner.width()))
                p.drawText(inner, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, text)

    def _edge_at(self, pos: QPointF) -> int:
        if pos.y() < self.STRIP:
            return -1
        return next((i for i, b in enumerate(self._blocks) if i > 0 and abs(self._x(b[0]) - pos.x()) < 6), -1)

    def _block_at(self, pos: QPointF) -> int:
        if pos.y() < self.STRIP:
            return -1
        sec = self._sec(pos.x())
        return next((i for i, b in enumerate(self._blocks) if b[0] <= sec < b[1]), -1)

    def mousePressEvent(self, event) -> None:
        if not self.duration:
            return
        if event.button() == Qt.MouseButton.RightButton:
            index = self._block_at(event.position())
            if index >= 0:
                self.segmentMenu.emit(index, event.globalPosition().toPoint())
            return
        self._edge = self._edge_at(event.position())
        if self._edge < 0:
            self._scrubbing = True
            self._scrub(event.position())

    def mouseMoveEvent(self, event) -> None:
        if self._edge > 0:
            low = self._blocks[self._edge - 1][0] + 0.1
            high = self._blocks[self._edge][1] - 0.1
            sec = min(max(self._sec(event.position().x()), low), high)
            a, b = self._blocks[self._edge - 1], self._blocks[self._edge]
            self._blocks[self._edge - 1] = (a[0], sec, a[2], a[3])
            self._blocks[self._edge] = (sec, b[1], b[2], b[3])
            self.position = sec
            self.update()
            self.scrubbed.emit(sec)
        elif self._scrubbing:
            self._scrub(event.position())
        else:
            self.setCursor(Qt.CursorShape.SplitHCursor if self._edge_at(event.position()) > 0
                           else Qt.CursorShape.PointingHandCursor)

    def mouseReleaseEvent(self, _event) -> None:
        if self._edge > 0:
            edge, self._edge = self._edge, -1
            self.segmentMoved.emit(edge, self._blocks[edge][0])
        elif self._scrubbing:
            self._scrubbing = False
            self.released.emit(self.position)

    def _scrub(self, pos: QPointF) -> None:
        self.position = self._sec(pos.x())
        self.update()
        self.scrubbed.emit(self.position)


class Segmented(QFrame):
    changed = Signal(str)

    def __init__(self, options: Sequence[Tuple[str, str, str]]):
        """options: (key, label, tooltip)"""
        super().__init__()
        self.setObjectName("segmented")
        row = QHBoxLayout(self)
        row.setContentsMargins(1, 1, 1, 1)
        row.setSpacing(0)
        self.buttons: Dict[str, QPushButton] = {}
        for key, label, tip in options:
            button = QPushButton(label)
            button.setCheckable(True)
            button.setToolTip(tip)
            button.clicked.connect(lambda _=False, k=key: self._pick(k))
            row.addWidget(button, 1)
            self.buttons[key] = button

    def _pick(self, key: str) -> None:
        self.select(key)
        self.changed.emit(key)

    def select(self, key: Optional[str]) -> None:
        for k, button in self.buttons.items():
            button.setChecked(k == key)


class LabeledSlider(QWidget):
    """Name + value on top, slider below. Double-click the name to go back to the default."""
    changed = Signal(int)

    def __init__(self, label: str, default: int, tip: str, low: str = "", high: str = ""):
        super().__init__()
        self.default = default
        self.setToolTip(tip + "\n双击名字恢复默认")
        box = QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(2)
        head = QHBoxLayout()
        self.label = QLabel(label)
        self.value_label = QLabel(str(default))
        self.value_label.setObjectName("value")
        head.addWidget(self.label)
        head.addStretch(1)
        head.addWidget(self.value_label)
        box.addLayout(head)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, 100)
        self.slider.setValue(default)
        self.slider.setAccessibleName(label)
        self.slider.valueChanged.connect(self._on_change)
        box.addWidget(self.slider)
        if low or high:
            ends = QHBoxLayout()
            for text, stretch in ((low, 1), (high, 0)):
                end = QLabel(text)
                end.setObjectName("muted")
                ends.addWidget(end, stretch)
            box.addLayout(ends)

    def _on_change(self, value: int) -> None:
        self.value_label.setText(str(value))
        self.changed.emit(value)

    def value(self) -> int:
        return self.slider.value()

    def set_silently(self, value: int) -> None:
        self.slider.blockSignals(True)
        self.slider.setValue(value)
        self.slider.blockSignals(False)
        self.value_label.setText(str(value))

    def mouseDoubleClickEvent(self, _event) -> None:
        self.slider.setValue(self.default)


def icon_button(name: str, tip: str, tint: str = "text", checkable: bool = False,
                on_click: Optional[Callable] = None) -> QPushButton:
    button = QPushButton()
    button.setObjectName("ghost")
    button.setIcon(theme.icon(name, tint))
    button.setProperty("iconName", name)
    button.setProperty("iconTint", tint)
    button.setToolTip(tip)
    button.setAccessibleName(tip)
    button.setCheckable(checkable)
    button.setFixedSize(32, 32)
    if on_click:
        button.clicked.connect(on_click)
    return button


def section_label(text: str) -> QLabel:
    label = QLabel(text)
    label.setObjectName("section")
    return label


def rule() -> QFrame:
    line = QFrame()
    line.setObjectName("rule")
    line.setFixedHeight(1)
    return line
