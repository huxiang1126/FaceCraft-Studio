"""Draws the app icon: one face, half of it already somebody else. python icon.py out.png"""
import sys
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QImage, QLinearGradient, QPainter, QPainterPath, QPen

S = 1024
img = QImage(S, S, QImage.Format.Format_ARGB32_Premultiplied)
img.fill(Qt.GlobalColor.transparent)
p = QPainter(img)
p.setRenderHint(QPainter.RenderHint.Antialiasing)
plate = QPainterPath()
plate.addRoundedRect(QRectF(100, 100, 824, 824), 186, 186)
sky = QLinearGradient(0, 100, 0, 924)
sky.setColorAt(0, QColor("#2A2F3A"))
sky.setColorAt(1, QColor("#0E1014"))
p.fillPath(plate, sky)
p.setClipPath(plate)

face = QPainterPath(QPointF(512, 236))
face.cubicTo(672, 236, 742, 352, 736, 486)
face.cubicTo(730, 640, 628, 790, 512, 790)
face.cubicTo(396, 790, 294, 640, 288, 486)
face.cubicTo(282, 352, 352, 236, 512, 236)


def half(x, w, fill, ink, shift):
    p.save()
    p.setClipRect(QRectF(x, 0, w, S), Qt.ClipOperation.IntersectClip)
    p.translate(0, shift)
    p.fillPath(face, fill)
    p.setPen(QPen(ink, 30, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
    for cx in (412, 612):
        lid = QPainterPath(QPointF(cx - 42, 486))
        lid.quadTo(cx, 520, cx + 42, 486)
        p.drawPath(lid)
    smile = QPainterPath(QPointF(428, 640))
    smile.quadTo(512, 700, 596, 640)
    p.drawPath(smile)
    p.restore()


half(0, 502, QColor("#F4F5F8"), QColor("#14161B"), 0)
warm = QLinearGradient(512, 236, 740, 790)
warm.setColorAt(0, QColor("#FF375F"))
warm.setColorAt(1, QColor("#FF7A59"))
half(522, 502, warm, QColor("#FFFFFF"), -34)
p.end()
img.save(sys.argv[1])
