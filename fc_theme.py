"""Look and feel: neutral tokens for light and dark, one stylesheet, a few line icons."""

from __future__ import annotations

from PySide6.QtCore import QByteArray, QSize, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import QApplication

LIGHT = dict(
    bg="#EEF1F6", panel="rgba(255,255,255,0.78)", solid="#FFFFFF", raised="rgba(20,24,34,0.06)",
    hover="rgba(20,24,34,0.11)", line="rgba(255,255,255,0.90)", edge="rgba(20,24,34,0.12)", text="#11141B",
    muted="#59606E", faint="#969DAA", primary="#11141B", onPrimary="#FFFFFF", accent="#F5264F", accent2="#FF6A4D",
    warn="#B25E00", track="#C9D0DB", scrim="rgba(243,246,251,0.66)",
)
DARK = dict(
    bg="#0D0F14", panel="rgba(22,25,33,0.66)", solid="#1B1E26", raised="rgba(255,255,255,0.08)",
    hover="rgba(255,255,255,0.15)", line="rgba(255,255,255,0.11)", edge="rgba(255,255,255,0.13)", text="#F5F6F8",
    muted="#AEB5C2", faint="#737A88", primary="#F5F6F8", onPrimary="#11141B", accent="#FF375F", accent2="#FF7A59",
    warn="#FFB454", track="#4A505D", scrim="rgba(11,13,18,0.55)",
)
CHARACTER_COLORS = ["#3D8BFF", "#12B886", "#9B6BFF", "#F0509B", "#13B5D6", "#FF8A3D"]

current = dict(LIGHT)

ICONS = {
    "user": '<circle cx="12" cy="8.5" r="3.8"/><path d="M4.8 20c.9-3.8 3.7-5.8 7.2-5.8s6.3 2 7.2 5.8"/>',
    "plus": '<path d="M12 5v14M5 12h14"/>',
    "more": '<circle cx="5" cy="12" r="1.2"/><circle cx="12" cy="12" r="1.2"/><circle cx="19" cy="12" r="1.2"/>',
    "film": '<rect x="3" y="4" width="18" height="16" rx="3"/><path d="M8 4v16M16 4v16M3 9h5M3 15h5M16 9h5M16 15h5"/>',
    "camera": '<rect x="2.5" y="6" width="13" height="12" rx="3"/><path d="M15.5 11l6-3.5v9l-6-3.5"/>',
    "split": '<rect x="3" y="4" width="18" height="16" rx="3"/><path d="M12 4v16"/>',
    "zoom": '<circle cx="11" cy="11" r="6.5"/><path d="M16 16l5 5M11 8.5v5M8.5 11h5"/>',
    "prev": '<path d="M15 5l-7 7 7 7"/>',
    "next": '<path d="M9 5l7 7-7 7"/>',
    "play": '<path d="M7 4.5v15l12-7.5z"/>',
    "stop": '<rect x="6" y="6" width="12" height="12" rx="2"/>',
    "down": '<path d="M6 9l6 6 6-6"/>',
    "pause": '<path d="M8.5 5v14M15.5 5v14"/>',
    "voice": '<path d="M4 10v4M8 7v10M12 4v16M16 8v8M20 10.5v3"/>',
    "check": '<path d="M5 12.5l4.5 4.5L19 7.5"/>',
    "folder": '<path d="M3 7a2 2 0 012-2h4l2 2.5h8a2 2 0 012 2V17a2 2 0 01-2 2H5a2 2 0 01-2-2z"/>',
    "cut": '<path d="M12 3v18M7 8l-4 4 4 4M17 8l4 4-4 4"/>',
}


def apply_scheme(app: QApplication) -> None:
    dark = app.styleHints().colorScheme() == Qt.ColorScheme.Dark
    current.clear()
    current.update(DARK if dark else LIGHT)
    app.setStyleSheet(stylesheet(current))


def color(name: str) -> QColor:
    value = current[name]
    if value.startswith("rgba"):  # css notation, which QColor cannot read
        r, g, b, a = value[5:-1].split(",")
        return QColor(int(r), int(g), int(b), round(float(a) * 255))
    return QColor(value)


def pixmap(name: str, tint: str, size: int = 18) -> QPixmap:
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="{tint}" '
           f'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">{ICONS[name]}</svg>')
    ratio = 2
    pm = QPixmap(QSize(size, size) * ratio)
    pm.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pm)
    QSvgRenderer(QByteArray(svg.encode())).render(painter)
    painter.end()
    pm.setDevicePixelRatio(ratio)
    return pm


def icon(name: str, tint: str = "text", off: str = "faint") -> QIcon:
    result = QIcon(pixmap(name, current.get(tint, tint)))
    result.addPixmap(pixmap(name, current[off]), QIcon.Mode.Disabled)
    return result


def stylesheet(c: dict) -> str:
    # Panels are see-through; fc_panels.Backdrop paints the blurred picture behind them.
    glow = f"qlineargradient(x1:0,y1:0,x2:1,y2:1, stop:0 {c['accent']}, stop:1 {c['accent2']})"
    return f"""
* {{ font-family: ".AppleSystemUIFont", "PingFang SC"; font-size: 13px; color: {c['text']}; outline: none; }}
QMainWindow, QDialog, QMessageBox {{ background: {c['bg']}; }}
QLabel, QScrollArea, QScrollArea > QWidget > QWidget {{ background: transparent; border: none; }}
QFrame#panel {{ background: {c['panel']}; border: 1px solid {c['line']}; border-radius: 20px; }}
QFrame#inset {{ background: {c['raised']}; border: none; border-radius: 14px; }}
QFrame#floatbar {{ background: rgba(18,20,26,0.74); border: 1px solid rgba(255,255,255,0.17); border-radius: 21px; }}
QFrame#floatbar QPushButton {{ background: transparent; color: #FFFFFF; border: none; border-radius: 16px; padding: 7px 13px; }}
QFrame#floatbar QPushButton:hover {{ background: rgba(255,255,255,0.15); }}
QFrame#floatbar QPushButton:checked, QFrame#floatbar QPushButton:pressed {{ background: #FFFFFF; color: #11141B; }}
QFrame#floatbar QPushButton:disabled {{ color: rgba(255,255,255,0.38); }}
QLabel#brand {{ font-size: 16px; font-weight: 700; }}
QLabel#hero {{ font-size: 32px; font-weight: 700; }}
QLabel#lead {{ font-size: 15px; color: {c['muted']}; }}
QLabel#title, QLabel#section {{ font-size: 14px; font-weight: 600; }}
QLabel#clock {{ font-size: 14px; font-weight: 600; }}
QLabel#muted, QLabel#value {{ font-size: 12px; color: {c['muted']}; }}
QLabel#warn {{ font-size: 12px; color: {c['warn']}; }}
QFrame#rule {{ background: {c['edge']}; max-height: 1px; border: none; }}
QPushButton {{ background: {c['raised']}; border: 1px solid transparent; border-radius: 11px; padding: 8px 14px; font-weight: 500; }}
QPushButton:hover {{ background: {c['hover']}; }}
QPushButton:disabled {{ color: {c['faint']}; }}
QPushButton:focus {{ border: 1px solid {c['muted']}; }}
QPushButton#primary {{ background: {glow}; color: #FFFFFF; font-size: 15px; font-weight: 600; border: none;
    border-radius: 15px; padding: 13px 22px; }}
QPushButton#primary:hover {{ background: {c['accent']}; }}
QPushButton#primary:disabled {{ background: {c['raised']}; color: {c['faint']}; }}
QPushButton#play {{ background: {c['primary']}; border-radius: 19px; padding: 0; }}
QPushButton#play:disabled {{ background: {c['raised']}; }}
QPushButton#ghost {{ background: transparent; padding: 6px; }}
QPushButton#ghost:hover {{ background: {c['hover']}; }}
QPushButton#link {{ background: transparent; border: none; color: {c['muted']}; padding: 3px 0; text-align: left; font-size: 12px; }}
QPushButton#link:hover {{ color: {c['text']}; }}
QFrame#segmented {{ background: {c['raised']}; border-radius: 13px; }}
QFrame#segmented QPushButton {{ background: transparent; border: none; color: {c['muted']}; border-radius: 10px;
    padding: 7px 16px; margin: 2px; }}
QFrame#segmented QPushButton:hover {{ color: {c['text']}; }}
QFrame#segmented QPushButton:checked {{ background: {c['primary']}; color: {c['onPrimary']}; font-weight: 600; }}
QComboBox {{ background: {c['raised']}; border: none; border-radius: 10px; padding: 8px 11px; }}
QComboBox::drop-down {{ border: none; width: 22px; }}
QComboBox QAbstractItemView {{ background: {c['solid']}; border: 1px solid {c['edge']}; padding: 4px;
    selection-background-color: {c['hover']}; selection-color: {c['text']}; }}
QMenu {{ background: {c['solid']}; border: 1px solid {c['edge']}; border-radius: 10px; padding: 5px; }}
QMenu::item {{ padding: 7px 22px 7px 12px; border-radius: 6px; }}
QMenu::item:selected {{ background: {c['hover']}; }}
QMenu::item:disabled {{ color: {c['faint']}; }}
QMenu::separator {{ height: 1px; background: {c['edge']}; margin: 5px 8px; }}
QLineEdit {{ background: {c['solid']}; border: 1px solid {c['edge']}; border-radius: 8px; padding: 7px 9px; }}
QSlider {{ min-height: 20px; background: transparent; }}
QSlider::groove:horizontal {{ height: 5px; background: {c['track']}; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {c['text']}; border-radius: 2px; }}
QSlider::handle:horizontal {{ background: #FFFFFF; border: 1px solid {c['faint']}; width: 16px; height: 16px;
    margin: -7px 0; border-radius: 8px; }}
QSlider::sub-page:horizontal:disabled {{ background: {c['faint']}; }}
QProgressBar {{ background: {c['track']}; border: none; border-radius: 4px; max-height: 8px; min-height: 8px; }}
QProgressBar::chunk {{ background: {glow}; border-radius: 4px; }}
QScrollBar:vertical {{ background: transparent; width: 6px; }}
QScrollBar::handle:vertical {{ background: {c['track']}; border-radius: 3px; min-height: 30px; }}
QScrollBar::add-line, QScrollBar::sub-line, QScrollBar::add-page, QScrollBar::sub-page {{ background: none; height: 0; }}
QToolTip {{ background: {c['solid']}; color: {c['text']}; border: 1px solid {c['edge']}; padding: 5px 7px; }}
"""
