"""The larger building blocks: backdrop, character wall, close-up comparison, look pictures, start page."""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, QVariantAnimation, Signal
from PySide6.QtGui import QColor, QFont, QImage, QLinearGradient, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (
    QCheckBox, QFrame, QGridLayout, QHBoxLayout, QLabel, QPushButton, QSizePolicy, QVBoxLayout, QWidget,
)

import fc_theme as theme
from fc_voice import AUDIO_EXTS
from fc_widgets import IMAGE_EXTS, VIDEO_EXTS, dropped_files, icon_button, to_qimage

HINTS = QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform


def cover(p: QPainter, rect: QRectF, image: QImage, focus: float = 0.35) -> None:
    """Fill `rect` with the picture, cropping what does not fit."""
    if image.isNull():
        return
    scale = max(rect.width() / image.width(), rect.height() / image.height())
    w, h = rect.width() / scale, rect.height() / scale
    p.drawImage(rect, image, QRectF((image.width() - w) / 2, (image.height() - h) * focus, w, h))


def rounded(rect: QRectF, radius: float) -> QPainterPath:
    path = QPainterPath()
    path.addRoundedRect(rect, radius, radius)
    return path


def set_font(p: QPainter, base: QFont, size: int, weight=QFont.Weight.Normal) -> None:
    font = QFont(base)
    font.setPixelSize(size)
    font.setWeight(weight)
    p.setFont(font)


class Backdrop(QWidget):
    """Window background: the current picture, blurred beyond recognition, so the glass panels pick up its colours."""
    TITLE_HEIGHT = 48

    def __init__(self):
        super().__init__()
        self._grip = None
        self._resting = True
        self._now = self._rest()
        self._before: Optional[QImage] = None
        self._mix = 1.0
        self._fade = QVariantAnimation(self, startValue=0.0, endValue=1.0, duration=450)
        self._fade.valueChanged.connect(self._on_fade)

    @staticmethod
    def _rest() -> QImage:
        """Calm colour fields for when there is no picture yet."""
        h, w = 40, 64
        y, x = np.mgrid[0:h, 0:w].astype(np.float32)
        light = theme.current["text"] == theme.LIGHT["text"]
        base = (250, 244, 238) if light else (72, 48, 38)
        fields = (((4, 2, 24, (255, 196, 140)), (60, 4, 22, (255, 190, 196)), (34, 42, 26, (246, 226, 176)))
                  if light else ((4, 2, 26, (215, 105, 50)), (60, 4, 24, (170, 70, 120)), (36, 42, 26, (150, 110, 30))))
        image = np.full((h, w, 3), base, np.float32)
        for cx, cy, r, bgr in fields:
            weight = np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * (r * 0.6) ** 2))[..., None]
            image = image * (1 - weight) + np.array(bgr, np.float32) * weight
        return to_qimage(image.astype(np.uint8))

    def show_picture(self, bgr: Optional[np.ndarray], fade: bool = True) -> None:
        self._resting = bgr is None
        if bgr is None:
            new = self._rest()
        else:
            small = cv2.resize(bgr, (64, 40), interpolation=cv2.INTER_AREA)
            small = cv2.GaussianBlur(small, (0, 0), 6, borderType=cv2.BORDER_REPLICATE)
            hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV).astype(np.float32)
            hsv[..., 1] = np.minimum(hsv[..., 1] * 1.25, 215)
            hsv[..., 2] = np.clip(hsv[..., 2] * 1.1, 60, 230)
            new = to_qimage(cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR))
        self._before, self._now = self._now, new
        if fade:
            self._fade.stop()
            self._fade.start()
        else:
            self._mix = 1.0
            self.update()

    # The interface covers the system title bar, so its empty strip has to move the window itself.
    # Buttons keep their clicks; labels and gaps let the press through to here.

    def mousePressEvent(self, event) -> None:
        window = self.window()
        self._grip = None
        if (event.button() == Qt.MouseButton.LeftButton and event.position().y() < self.TITLE_HEIGHT
                and not window.isFullScreen()):
            self._grip = event.globalPosition().toPoint() - window.pos()

    def mouseMoveEvent(self, event) -> None:
        if self._grip is not None and event.buttons() & Qt.MouseButton.LeftButton:
            window, at = self.window(), event.globalPosition().toPoint()
            if window.isMaximized():  # keep the same share of the width under the pointer
                share = self._grip.x() / max(window.width(), 1)
                window.showNormal()
                self._grip.setX(int(share * window.width()))
            window.move(at - self._grip)

    def mouseReleaseEvent(self, _event) -> None:
        self._grip = None

    def mouseDoubleClickEvent(self, event) -> None:
        window = self.window()
        if event.position().y() < self.TITLE_HEIGHT and not window.isFullScreen():
            window.showNormal() if window.isMaximized() else window.showMaximized()

    def retheme(self) -> None:
        if self._resting:
            self.show_picture(None, fade=False)

    def _on_fade(self, value) -> None:
        self._mix = float(value)
        self.update()

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHints(HINTS)
        rect = QRectF(self.rect())
        if self._before is not None and self._mix < 1.0:
            p.drawImage(rect, self._before)
            p.setOpacity(self._mix)
        p.drawImage(rect, self._now)
        p.setOpacity(1.0)
        p.fillRect(rect, theme.color("scrim"))
        p.end()


class Switch(QCheckBox):
    """A checkbox drawn as a switch."""

    def sizeHint(self) -> QSize:
        return QSize(46 + self.fontMetrics().horizontalAdvance(self.text()), 26)

    minimumSizeHint = sizeHint

    def hitButton(self, pos) -> bool:
        return self.rect().contains(pos)

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHints(HINTS)
        y = (self.height() - 20) / 2
        p.setOpacity(1.0 if self.isEnabled() else 0.45)
        p.setPen(QPen(theme.color("text"), 1) if self.hasFocus() else Qt.PenStyle.NoPen)
        p.setBrush(theme.color("accent" if self.isChecked() else "track"))
        p.drawRoundedRect(QRectF(1, y, 34, 20), 10, 10)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#FFFFFF"))
        p.drawEllipse(QRectF(17 if self.isChecked() else 3, y + 2, 16, 16))
        p.setPen(theme.color("text"))
        p.drawText(QRectF(43, 0, self.width() - 43, self.height()), Qt.AlignmentFlag.AlignVCenter, self.text())
        p.end()


class PortraitTile(QWidget):
    """One character on the wall. Takes photos and recordings by drag and drop."""
    clicked = Signal(str)
    menuRequested = Signal(str, object)
    photosDropped = Signal(str, object)
    voiceDropped = Signal(str, str)

    def __init__(self, char_id: str, name: str, kind: str, thumb: Optional[np.ndarray] = None,
                 tint: str = "#FFFFFF", selected: bool = False, voice: bool = False, photos: int = 0):
        """kind: 'char', 'none' (keep the original face) or 'add'"""
        super().__init__()
        self.char_id, self.name, self.kind = char_id, name, kind
        self.tint, self.selected, self.voice, self.photos = QColor(tint), selected, voice, photos
        self._image = to_qimage(thumb) if thumb is not None and thumb.size else None
        self._hover = self._drop = False
        self.setFixedHeight(150 if kind == "char" else 60)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.setAccessibleName(name)
        self.setAcceptDrops(kind != "none")
        self.setToolTip({"char": f"{name}\n点一下用 TA，右键有更多", "add": "选同一个人的几张照片，也可以直接拖进来",
                         "none": "这一段不换脸"}[kind])

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHints(HINTS)
        rect = QRectF(self.rect()).adjusted(3, 3, -3, -3)
        path = rounded(rect, 15)
        p.fillPath(path, theme.color("hover" if self._hover else "raised"))
        if self.kind == "char":
            self._paint_person(p, rect, path)
        else:
            mark = theme.pixmap("plus" if self.kind == "add" else "user", theme.current["muted"], 18)
            set_font(p, self.font(), 13, QFont.Weight.DemiBold)
            width = 26 + p.fontMetrics().horizontalAdvance(self.name)
            x = rect.center().x() - width / 2
            p.drawPixmap(QPointF(x, rect.center().y() - 9), mark)
            p.setPen(theme.color("text"))
            p.drawText(QRectF(x + 26, rect.y(), width, rect.height()), Qt.AlignmentFlag.AlignVCenter, self.name)
        if self._drop or self.hasFocus() or self.selected or self.kind == "add":
            strong = self.selected or self._drop
            colour = self.tint if self.selected and self.kind == "char" else theme.color("text" if strong else "faint")
            p.setPen(QPen(colour, 3 if strong else 1.2,
                          Qt.PenStyle.DashLine if self._drop or self.kind == "add" else Qt.PenStyle.SolidLine))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRoundedRect(rect.adjusted(-1, -1, 1, 1) if strong else rect, 16, 16)
        p.end()

    def _paint_person(self, p: QPainter, rect: QRectF, path: QPainterPath) -> None:
        p.save()
        p.setClipPath(path)
        if self._image is not None:
            grow = 4 if self._hover else 0
            cover(p, rect.adjusted(-grow, -grow, grow, grow), self._image)
        shade = QLinearGradient(rect.left(), rect.bottom() - 62, rect.left(), rect.bottom())
        shade.setColorAt(0, QColor(0, 0, 0, 0))
        shade.setColorAt(1, QColor(0, 0, 0, 190))
        p.fillRect(rect, shade)
        p.restore()
        p.setPen(QColor("#FFFFFF"))
        set_font(p, self.font(), 13, QFont.Weight.DemiBold)
        name = p.fontMetrics().elidedText(self.name, Qt.TextElideMode.ElideRight, int(rect.width() - 18))
        p.drawText(QRectF(rect.x() + 10, rect.bottom() - 41, rect.width(), 18), Qt.AlignmentFlag.AlignVCenter, name)
        set_font(p, self.font(), 11)
        p.setPen(QColor(255, 255, 255, 205))
        p.drawText(QRectF(rect.x() + 10, rect.bottom() - 24, rect.width(), 16), Qt.AlignmentFlag.AlignVCenter,
                   f"{self.photos} 张照片")
        p.setPen(Qt.PenStyle.NoPen)
        if self.voice:
            p.setBrush(QColor(12, 13, 16, 165))
            p.drawEllipse(QRectF(rect.right() - 31, rect.y() + 7, 24, 24))
            p.drawPixmap(QPointF(rect.right() - 26, rect.y() + 12), theme.pixmap("voice", "#FFFFFF", 14))
        if self.selected:
            p.setBrush(self.tint)
            p.drawEllipse(QRectF(rect.x() + 7, rect.y() + 7, 24, 24))
            p.drawPixmap(QPointF(rect.x() + 12, rect.y() + 12), theme.pixmap("check", "#FFFFFF", 14))

    def enterEvent(self, _event) -> None:
        self._hover = True
        self.update()

    def leaveEvent(self, _event) -> None:
        self._hover = False
        self.update()

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.RightButton and self.kind == "char":
            self.menuRequested.emit(self.char_id, event.globalPosition().toPoint())
        elif event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit(self.char_id)

    def keyPressEvent(self, event) -> None:
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.clicked.emit(self.char_id)
        else:
            super().keyPressEvent(event)

    def _mark(self, on: bool) -> None:
        self._drop = on
        self.update()

    def dragEnterEvent(self, event) -> None:
        if dropped_files(event, IMAGE_EXTS + (AUDIO_EXTS if self.kind == "char" else ())):
            event.acceptProposedAction()
            self._mark(True)

    def dragLeaveEvent(self, _event) -> None:
        self._mark(False)

    def dropEvent(self, event) -> None:
        self._mark(False)
        photos = dropped_files(event, IMAGE_EXTS)
        sounds = dropped_files(event, AUDIO_EXTS) if self.kind == "char" else []
        if photos or sounds:
            event.acceptProposedAction()
        if photos:
            self.photosDropped.emit(self.char_id, photos)
        if sounds:
            self.voiceDropped.emit(self.char_id, sounds[0])


class PhotoStrip(QWidget):
    """The photos a character is built from, plus a slot to add more."""
    addRequested = Signal()

    def __init__(self):
        super().__init__()
        self.setFixedHeight(46)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip("加几张不同角度的照片")
        self._images: List[QImage] = []

    def set_photos(self, paths: Sequence[str]) -> None:
        self._images = []
        for path in list(paths)[:4]:
            image = QImage(path)
            if not image.isNull():
                self._images.append(image.scaled(140, 140, Qt.AspectRatioMode.KeepAspectRatioByExpanding,
                                                 Qt.TransformationMode.SmoothTransformation))
        self.update()

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHints(HINTS)
        for i, image in enumerate(self._images):
            rect = QRectF(i * 47, 1, 42, 44)
            p.save()
            p.setClipPath(rounded(rect, 10))
            cover(p, rect, image, 0.15)
            p.restore()
        slot = QRectF(len(self._images) * 47 + 1, 2, 40, 42)
        p.setPen(QPen(theme.color("faint"), 1.2, Qt.PenStyle.DashLine))
        p.setBrush(theme.color("raised"))
        p.drawRoundedRect(slot, 10, 10)
        p.drawPixmap(QPointF(slot.center().x() - 8, slot.center().y() - 8),
                     theme.pixmap("plus", theme.current["muted"], 16))
        p.end()

    def mousePressEvent(self, _event) -> None:
        self.addRequested.emit()


class CharacterDetail(QFrame):
    """What the chosen character is made of: photos and voice, both one click away."""
    addPhotos = Signal(str)
    voiceMenu = Signal(str, object)
    hear = Signal(str)
    more = Signal(str, object)

    def __init__(self, with_voice: bool):
        super().__init__()
        self.setObjectName("inset")
        self.char_id = ""
        box = QVBoxLayout(self)
        box.setContentsMargins(12, 9, 10, 11)
        box.setSpacing(7)
        head = QHBoxLayout()
        self.name = QLabel()
        self.name.setObjectName("title")
        self.menu_button = icon_button("more", "改名、删除…", "muted")
        self.menu_button.clicked.connect(lambda: self._ask(self.more, self.menu_button))
        head.addWidget(self.name, 1)
        head.addWidget(self.menu_button)
        box.addLayout(head)
        self.photos = PhotoStrip()
        self.photos.addRequested.connect(lambda: self.addPhotos.emit(self.char_id))
        box.addWidget(self.photos)
        self.tip = QLabel()
        self.tip.setObjectName("muted")
        self.tip.setWordWrap(True)
        box.addWidget(self.tip)
        row = QHBoxLayout()
        row.setSpacing(6)
        self.btn_voice = QPushButton()
        self.btn_voice.clicked.connect(lambda: self._ask(self.voiceMenu, self.btn_voice))
        self.btn_hear = QPushButton("试听")
        self.btn_hear.clicked.connect(lambda: self.hear.emit(self.char_id))
        row.addWidget(self.btn_voice, 1)
        row.addWidget(self.btn_hear)
        box.addLayout(row)
        self.btn_voice.setVisible(with_voice)

    def _ask(self, signal, button: QPushButton) -> None:
        signal.emit(self.char_id, button.mapToGlobal(button.rect().bottomLeft()))

    def show_character(self, char, tip: str) -> None:
        self.setVisible(char is not None)
        if char is None:
            return
        self.char_id = char.id
        self.name.setText(self.name.fontMetrics().elidedText(char.name, Qt.TextElideMode.ElideRight, 150))
        self.photos.set_photos(char.image_paths)
        self.tip.setText(tip)
        self.tip.setVisible(bool(tip))
        self.btn_voice.setText("换个声音" if char.voice_path else "给 TA 加声音")
        self.btn_voice.setIcon(theme.icon("voice"))
        self.btn_hear.setVisible(bool(char.voice_path))


class CloseUp(QWidget):
    """The person, the original face and the result side by side, with a bar for how alike they are."""

    def __init__(self):
        super().__init__()
        self.setFixedHeight(182)
        self._images: List[Optional[QImage]] = [None, None, None]
        self._score: Optional[float] = None

    @staticmethod
    def _crop(frame: Optional[np.ndarray], bbox) -> Optional[QImage]:
        if frame is None or bbox is None:
            return None
        x1, y1, x2, y2 = map(float, bbox)
        w, h = (x2 - x1) * 1.24, (y2 - y1) * 1.2
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        part = frame[max(0, int(cy - h / 2)):int(cy + h / 2), max(0, int(cx - w / 2)):int(cx + w / 2)]
        return to_qimage(part) if part.size else None

    def show_faces(self, person: Optional[np.ndarray], before, after, bbox, score: Optional[float]) -> None:
        self._images = [to_qimage(person) if person is not None and person.size else None,
                        self._crop(before, bbox), self._crop(after, bbox)]
        self._score = score
        self.update()

    def clear(self) -> None:
        self._images, self._score = [None] * 3, None
        self.update()

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHints(HINTS)
        gap = 6
        wide = (self.width() - 2 * gap) / 3
        for i, (image, label) in enumerate(zip(self._images, ("要变成", "原片", "换好"))):
            rect = QRectF(i * (wide + gap), 0, wide, 134)
            path = rounded(rect, 12)
            p.fillPath(path, theme.color("raised"))
            if image is not None:
                p.save()
                p.setClipPath(path)
                cover(p, rect, image, 0.5)
                p.restore()
            else:
                p.drawPixmap(QPointF(rect.center().x() - 12, 50), theme.pixmap("user", theme.current["faint"], 24))
            set_font(p, self.font(), 11, QFont.Weight.DemiBold)
            tag = QRectF(rect.x() + 6, rect.bottom() - 24, p.fontMetrics().horizontalAdvance(label) + 14, 18)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(12, 13, 16, 165))
            p.drawRoundedRect(tag, 9, 9)
            p.setPen(QColor("#FFFFFF"))
            p.drawText(tag, Qt.AlignmentFlag.AlignCenter, label)
        if self._score is None:
            words, share = "有画面之后，这里能看到脸的特写", 0.0
        else:
            share = min(1.0, max(0.0, self._score))
            words = ("很像" if share >= 0.62 else "比较像" if share >= 0.45 else "不太像，给角色加几张照片")
        set_font(p, self.font(), 12)
        p.setPen(theme.color("muted"))
        p.drawText(QRectF(0, 142, self.width(), 18), Qt.AlignmentFlag.AlignVCenter,
                   words if self._score is None else f"像不像 TA：{words}")
        if self._score is not None:
            p.setPen(theme.color("text"))
            p.drawText(QRectF(0, 142, self.width(), 18),
                       Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight, f"{share * 100:.0f}")
        bar = QRectF(0, 167, self.width(), 6)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(theme.color("track"))
        p.drawRoundedRect(bar, 3, 3)
        if share > 0:
            fill = QLinearGradient(bar.left(), 0, bar.right(), 0)
            fill.setColorAt(0, theme.color("accent"))
            fill.setColorAt(1, theme.color("accent2"))
            p.setBrush(fill)
            p.drawRoundedRect(QRectF(0, 167, max(6.0, bar.width() * share), 6), 3, 3)
        p.end()


class LookPicker(QWidget):
    """Choose a look by its result on the current face instead of by its name."""
    changed = Signal(str)

    def __init__(self, options: Sequence[Tuple[str, str, str, str]]):
        """options: (key, name, short note, tooltip)"""
        super().__init__()
        self.options = list(options)
        self.current: Optional[str] = None
        self._images: Dict[str, QImage] = {}
        self._hover = -1
        self.setFixedHeight(142)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)

    def select(self, key: Optional[str]) -> None:
        self.current = key
        self.update()

    def set_pictures(self, pictures: Dict[str, np.ndarray]) -> None:
        self._images = {k: to_qimage(v) for k, v in pictures.items() if v is not None and v.size}
        self.update()

    def _rect(self, i: int) -> QRectF:
        wide = (self.width() - 12) / len(self.options)
        return QRectF(i * (wide + 6), 0, wide, self.height())

    def _index(self, pos) -> int:
        return next((i for i in range(len(self.options)) if self._rect(i).contains(pos)), -1)

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHints(HINTS)
        for i, (key, name, note, _tip) in enumerate(self.options):
            chosen = key == self.current
            rect = self._rect(i).adjusted(2, 2, -2, -2)
            p.fillPath(rounded(rect, 13), theme.color("hover" if chosen or i == self._hover else "raised"))
            picture = QRectF(rect.x(), rect.y(), rect.width(), 96)
            image = self._images.get(key)
            if image is not None:
                p.save()
                p.setClipPath(rounded(rect, 13))
                p.setClipRect(picture, Qt.ClipOperation.IntersectClip)
                cover(p, picture, image, 0.5)
                p.restore()
            else:
                p.drawPixmap(QPointF(picture.center().x() - 11, picture.center().y() - 11),
                             theme.pixmap("user", theme.current["faint"], 22))
            set_font(p, self.font(), 13, QFont.Weight.DemiBold)
            p.setPen(theme.color("text"))
            p.drawText(QRectF(rect.x(), rect.y() + 99, rect.width(), 18), Qt.AlignmentFlag.AlignCenter, name)
            set_font(p, self.font(), 11)
            p.setPen(theme.color("muted"))
            p.drawText(QRectF(rect.x(), rect.y() + 117, rect.width(), 15), Qt.AlignmentFlag.AlignCenter, note)
            if chosen:
                p.setPen(QPen(theme.color("accent"), 2.5))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawRoundedRect(rect, 13, 13)
        p.end()

    def mouseMoveEvent(self, event) -> None:
        index = self._index(event.position())
        if index != self._hover:
            self._hover = index
            self.setToolTip(self.options[index][3] if index >= 0 else "")
            self.update()

    def leaveEvent(self, _event) -> None:
        self._hover = -1
        self.update()

    def _choose(self, index: int) -> None:
        self.select(self.options[index][0])
        self.changed.emit(self.options[index][0])

    def mousePressEvent(self, event) -> None:
        index = self._index(event.position())
        if index >= 0 and event.button() == Qt.MouseButton.LeftButton:
            self._choose(index)

    def keyPressEvent(self, event) -> None:
        step = {Qt.Key.Key_Left: -1, Qt.Key.Key_Right: 1}.get(event.key())
        if step is None:
            super().keyPressEvent(event)
            return
        keys = [o[0] for o in self.options]
        at = keys.index(self.current) if self.current in keys else 0
        self._choose((at + step) % len(keys))


class PortraitFan(QWidget):
    """The user's own characters, fanned out like prints on a table."""

    def __init__(self):
        super().__init__()
        self.setFixedHeight(246)
        self._people: List[Tuple[QImage, QColor]] = []

    def set_people(self, people) -> None:
        self._people = [(to_qimage(thumb), QColor(tint)) for thumb, tint in people[:5] if thumb is not None]
        self.update()

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHints(HINTS)
        count = len(self._people) or 3
        order = sorted(range(count), key=lambda i: -abs(i - (count - 1) / 2))  # the middle one lies on top
        for i in order:
            off = i - (count - 1) / 2
            p.save()
            p.translate(self.width() / 2 + off * 104, 108 + abs(off) * 9)
            p.rotate(off * 6)
            card = QRectF(-62, -82, 124, 160)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(0, 0, 0, 10))
            for spread in range(9, 0, -1):
                p.drawRoundedRect(card.adjusted(-spread, -spread + 3, spread, spread + 3), 18 + spread, 18 + spread)
            p.fillPath(rounded(card, 18), QColor(theme.current["solid"]))
            if i < len(self._people):
                image, _tint = self._people[i]
                p.save()
                p.setClipPath(rounded(card, 18))
                cover(p, card, image)
                p.restore()
            else:
                p.drawPixmap(QPointF(-18, -20), theme.pixmap("user", theme.current["faint"], 36))
            p.setPen(QPen(QColor(255, 255, 255, 170), 2))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRoundedRect(card, 18, 18)
            p.restore()
        p.end()


class RecentTile(QWidget):
    clicked = Signal(str)

    def __init__(self, path: str, thumb: str):
        super().__init__()
        self.path, self._image = path, QImage(thumb)
        self.setFixedSize(148, 92)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip(path)

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHints(HINTS)
        rect = QRectF(self.rect())
        p.setClipPath(rounded(rect, 13))
        p.fillRect(rect, theme.color("raised"))
        cover(p, rect, self._image)
        shade = QLinearGradient(0, 44, 0, 92)
        shade.setColorAt(0, QColor(0, 0, 0, 0))
        shade.setColorAt(1, QColor(0, 0, 0, 185))
        p.fillRect(rect, shade)
        set_font(p, self.font(), 11, QFont.Weight.DemiBold)
        p.setPen(QColor("#FFFFFF"))
        name = p.fontMetrics().elidedText(os.path.basename(self.path), Qt.TextElideMode.ElideMiddle, 128)
        p.drawText(QRectF(10, 68, 132, 18), Qt.AlignmentFlag.AlignVCenter, name)
        p.end()

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit(self.path)


class HomePage(QWidget):
    """Shown until there is a film or a picture to work on."""
    fileDropped = Signal(str)
    openRequested = Signal()
    cameraRequested = Signal()

    def __init__(self):
        super().__init__()
        self.setAcceptDrops(True)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._drop = False
        box = QVBoxLayout(self)
        box.setContentsMargins(24, 16, 24, 20)
        box.setSpacing(0)
        box.addStretch(3)
        self.fan = PortraitFan()
        box.addWidget(self.fan)
        box.addSpacing(18)
        title = QLabel("把视频拖进来，脸就换好了")
        title.setObjectName("hero")
        lead = QLabel("左边选要变成谁，视频和图片都行。全程在这台 Mac 上处理，不上传。")
        lead.setObjectName("lead")
        for label in (title, lead):
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            box.addWidget(label)
            box.addSpacing(8)
        row = QHBoxLayout()
        row.setSpacing(10)
        self.btn_open = QPushButton("选择视频或图片")
        self.btn_open.setObjectName("primary")
        self.btn_open.clicked.connect(self.openRequested)
        self.btn_camera = QPushButton("用摄像头试一下")
        self.btn_camera.setMinimumHeight(44)
        self.btn_camera.clicked.connect(self.cameraRequested)
        row.addStretch(1)
        row.addWidget(self.btn_open)
        row.addWidget(self.btn_camera)
        row.addStretch(1)
        box.addSpacing(12)
        box.addLayout(row)
        box.addStretch(2)
        self.recent_box = QWidget()
        recent = QVBoxLayout(self.recent_box)
        recent.setContentsMargins(0, 0, 0, 0)
        recent.setSpacing(8)
        label = QLabel("最近用过")
        label.setObjectName("muted")
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        recent.addWidget(label)
        self.recent_row = QHBoxLayout()
        self.recent_row.setSpacing(10)
        recent.addLayout(self.recent_row)
        box.addWidget(self.recent_box)
        box.addStretch(1)
        self.recent_box.hide()

    def set_recent(self, items: Sequence[Tuple[str, str]]) -> None:
        while self.recent_row.count():
            widget = self.recent_row.takeAt(0).widget()
            if widget:
                widget.hide()
                widget.deleteLater()
        self.recent_row.addStretch(1)
        for path, thumb in list(items)[:4]:
            tile = RecentTile(path, thumb)
            tile.clicked.connect(self.fileDropped)
            self.recent_row.addWidget(tile)
        self.recent_row.addStretch(1)
        self.recent_box.setVisible(bool(items))

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHints(HINTS)
        p.setPen(QPen(theme.color("accent" if self._drop else "edge"), 2 if self._drop else 1.5, Qt.PenStyle.DashLine))
        p.setBrush(theme.color("raised") if self._drop else Qt.BrushStyle.NoBrush)
        p.drawRoundedRect(QRectF(self.rect()).adjusted(4, 4, -4, -4), 24, 24)
        p.end()

    def _mark(self, on: bool) -> None:
        self._drop = on
        self.update()

    def dragEnterEvent(self, event) -> None:
        if dropped_files(event, IMAGE_EXTS + VIDEO_EXTS):
            event.acceptProposedAction()
            self._mark(True)

    def dragLeaveEvent(self, _event) -> None:
        self._mark(False)

    def dropEvent(self, event) -> None:
        self._mark(False)
        files = dropped_files(event, IMAGE_EXTS + VIDEO_EXTS)
        if files:
            event.acceptProposedAction()
            self.fileDropped.emit(files[0])


def tile_grid() -> Tuple[QWidget, QGridLayout]:
    holder = QWidget()
    grid = QGridLayout(holder)
    grid.setContentsMargins(0, 0, 0, 0)
    grid.setSpacing(4)
    grid.setColumnStretch(0, 1)
    grid.setColumnStretch(1, 1)
    return holder, grid
