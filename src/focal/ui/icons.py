"""Draw small, theme-aware interface icons without desktop icon dependencies."""

from PySide6.QtCore import QPointF, QSize, Qt
from PySide6.QtGui import QIcon, QPainter, QPalette, QPen, QPixmap, QPolygonF

# Each stroke is a sequence of x/y pairs on a 24-unit canvas.
_STROKES: dict[str, tuple[tuple[int, ...], ...]] = {
    "photos": (
        (3, 4, 21, 4, 21, 20, 3, 20, 3, 4),
        (3, 17, 9, 11, 13, 15, 17, 10, 21, 14),
        (8, 8, 9, 8),
    ),
    "video": ((3, 4, 21, 4, 21, 20, 3, 20, 3, 4), (10, 8, 16, 12, 10, 16, 10, 8)),
    "play": ((8, 4, 20, 12, 8, 20, 8, 4),),
    "pause": ((8, 5, 8, 19), (16, 5, 16, 19)),
    "speaker": (
        (3, 9, 7, 9, 12, 5, 12, 19, 7, 15, 3, 15, 3, 9),
        (15, 9, 17, 12, 15, 15),
        (18, 6, 21, 9, 22, 12, 21, 15, 18, 18),
    ),
    "muted": (
        (3, 9, 7, 9, 12, 5, 12, 19, 7, 15, 3, 15, 3, 9),
        (16, 9, 22, 15),
        (22, 9, 16, 15),
    ),
    "document": (
        (5, 3, 14, 3, 19, 8, 19, 21, 5, 21, 5, 3),
        (14, 3, 14, 8, 19, 8),
        (8, 12, 16, 12),
        (8, 16, 16, 16),
    ),
    "timeline": (
        (4, 5, 20, 5, 20, 21, 4, 21, 4, 5),
        (4, 10, 20, 10),
        (8, 3, 8, 7),
        (16, 3, 16, 7),
        (8, 15, 11, 15),
    ),
    "people": (
        (8, 12, 5, 10, 5, 6, 8, 4, 11, 6, 11, 10, 8, 12),
        (2, 20, 2, 17, 5, 15, 11, 15, 14, 17, 14, 20),
        (16, 5, 19, 7, 19, 10, 16, 12),
        (17, 15, 20, 16, 22, 19),
    ),
    "search": (
        (14, 14, 18, 18, 21, 21),
        (10, 3, 14, 5, 17, 9, 16, 13, 13, 16, 8, 16, 4, 13, 3, 9, 5, 5, 10, 3),
    ),
    "explore": ((12, 2, 14, 9, 21, 12, 14, 14, 12, 22, 9, 14, 2, 12, 9, 9, 12, 2),),
    "tags": ((3, 3, 12, 3, 21, 12, 12, 21, 3, 12, 3, 3), (7, 7, 8, 7)),
    "folder": ((3, 6, 9, 6, 11, 8, 21, 8, 21, 20, 3, 20, 3, 6),),
    "places": ((12, 22, 5, 12, 5, 7, 8, 4, 12, 3, 16, 4, 19, 7, 19, 12, 12, 22), (11, 9, 13, 9)),
    "star": ((12, 3, 15, 9, 22, 10, 17, 15, 18, 21, 12, 18, 6, 21, 7, 15, 2, 10, 9, 9, 12, 3),),
    "recent": (
        (12, 6, 12, 12, 16, 14),
        (12, 3, 17, 4, 21, 9, 21, 15, 17, 20, 12, 21, 7, 20, 3, 15, 3, 9, 7, 4, 12, 3),
    ),
    "copies": ((8, 8, 21, 8, 21, 21, 8, 21, 8, 8), (16, 4, 4, 4, 4, 16)),
    "trash": (
        (3, 6, 21, 6),
        (9, 6, 9, 3, 15, 3, 15, 6),
        (5, 6, 6, 21, 18, 21, 19, 6),
        (10, 10, 10, 17),
        (14, 10, 14, 17),
    ),
    "settings": (
        (4, 6, 20, 6),
        (4, 12, 20, 12),
        (4, 18, 20, 18),
        (8, 3, 8, 9),
        (16, 9, 16, 15),
        (10, 15, 10, 21),
    ),
    "add": ((3, 6, 9, 6, 11, 8, 21, 8, 21, 20, 3, 20, 3, 6), (9, 14, 15, 14), (12, 11, 12, 17)),
    "refresh": (
        (20, 9, 17, 5, 12, 3, 7, 5, 4, 9),
        (20, 4, 20, 9, 15, 9),
        (4, 15, 7, 19, 12, 21, 17, 19, 20, 15),
        (4, 20, 4, 15, 9, 15),
    ),
    "back": ((11, 5, 4, 12, 11, 19), (4, 12, 20, 12)),
    "next": ((13, 5, 20, 12, 13, 19), (4, 12, 20, 12)),
    "sidebar": ((3, 5, 21, 5, 21, 19, 3, 19, 3, 5), (9, 5, 9, 19)),
    "fullscreen": (
        (3, 9, 3, 3, 9, 3),
        (15, 3, 21, 3, 21, 9),
        (21, 15, 21, 21, 15, 21),
        (9, 21, 3, 21, 3, 15),
    ),
    "fit": (
        (9, 3, 9, 9, 3, 9),
        (15, 3, 15, 9, 21, 9),
        (21, 15, 15, 15, 15, 21),
        (9, 21, 9, 15, 3, 15),
    ),
    "actual": ((3, 5, 21, 5, 21, 19, 3, 19, 3, 5), (8, 9, 10, 9, 10, 15), (14, 9, 16, 9, 16, 15)),
    "rotate": (
        (20, 9, 17, 5, 12, 3, 7, 5, 4, 9, 4, 15, 7, 19, 12, 21, 17, 19, 20, 15),
        (20, 4, 20, 9, 15, 9),
    ),
}


def ui_icon(name: str, palette: QPalette, *, accent: bool = False, filled: bool = False) -> QIcon:
    """Render a scalable-looking 18-pixel glyph for normal, selected and disabled states."""
    icon = QIcon()
    role = QPalette.ColorRole.HighlightedText if accent else QPalette.ColorRole.WindowText
    for mode, group, color_role in (
        (QIcon.Mode.Normal, QPalette.ColorGroup.Active, role),
        (QIcon.Mode.Selected, QPalette.ColorGroup.Active, QPalette.ColorRole.HighlightedText),
        (QIcon.Mode.Disabled, QPalette.ColorGroup.Disabled, QPalette.ColorRole.WindowText),
    ):
        color = palette.color(group, color_role)
        for scale in (1, 2, 3):
            pixmap = QPixmap(QSize(18, 18) * scale)
            pixmap.setDevicePixelRatio(scale)
            pixmap.fill(Qt.GlobalColor.transparent)
            painter = QPainter(pixmap)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.scale(0.75, 0.75)
            pen = QPen(color, 1.7)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            painter.setPen(pen)
            for stroke in _STROKES[name]:
                points = QPolygonF(
                    [QPointF(x, y) for x, y in zip(stroke[::2], stroke[1::2], strict=True)]
                )
                if filled:
                    painter.setBrush(color)
                    painter.drawPolygon(points)
                else:
                    painter.drawPolyline(points)
            painter.end()
            icon.addPixmap(pixmap, mode)
    return icon
