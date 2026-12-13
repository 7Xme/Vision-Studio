"""Reusable widgets: cards, logs, live video view, empty states."""

from __future__ import annotations

import time
from typing import Iterable, Sequence

import numpy as np
from PySide6.QtCore import Qt, QRectF, QSize, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from ..core.geometry import Detection
from ..core.labels import class_color
from . import theme


class Card(QFrame):
    """A padded panel with a title row and a content layout."""

    def __init__(
        self,
        title: str | None = None,
        subtitle: str | None = None,
        parent: QWidget | None = None,
        alt: bool = False,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("CardAlt" if alt else "Card")
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(16, 14, 16, 16)
        self._layout.setSpacing(10)
        if title:
            header = QHBoxLayout()
            header.setSpacing(8)
            title_label = QLabel(title)
            title_label.setObjectName("H2")
            header.addWidget(title_label)
            header.addStretch(1)
            self.header_actions = QHBoxLayout()
            self.header_actions.setSpacing(6)
            header.addLayout(self.header_actions)
            self._layout.addLayout(header)
            if subtitle:
                sub = QLabel(subtitle)
                sub.setObjectName("Muted")
                sub.setWordWrap(True)
                self._layout.addWidget(sub)

    def content(self) -> QVBoxLayout:
        return self._layout

    def add(self, widget: QWidget, stretch: int = 0) -> QWidget:
        self._layout.addWidget(widget, stretch)
        return widget

    def add_layout(self, layout, stretch: int = 0):
        self._layout.addLayout(layout, stretch)
        return layout


def divider() -> QFrame:
    line = QFrame()
    line.setFixedHeight(1)
    line.setStyleSheet(f"background-color: {theme.BORDER_SOFT}; border: none;")
    return line


def scroll_column(widget: QWidget, width: int, horizontal: bool = False) -> QScrollArea:
    """Put a sidebar column in a frameless vertical scroll area.

    Keeps every control reachable on short screens instead of letting Qt
    squeeze form rows on top of each other.
    """
    area = QScrollArea()
    area.setWidgetResizable(True)
    area.setFrameShape(QFrame.Shape.NoFrame)
    area.setHorizontalScrollBarPolicy(
        Qt.ScrollBarPolicy.ScrollBarAlwaysOn if horizontal else Qt.ScrollBarPolicy.ScrollBarAlwaysOff
    )
    area.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
    area.setFixedWidth(width)
    area.setWidget(widget)
    area.setStyleSheet(
        "QScrollArea { background: transparent; border: none; }"
        "QScrollArea > QWidget > QWidget { background: transparent; }"
        "QScrollBar:vertical { width: 8px; background: transparent; }"
    )
    return area


def badge(text: str, kind: str = "badge") -> QLabel:
    label = QLabel(text)
    label.setObjectName(
        {"badge": "Badge", "accent": "BadgeAccent", "success": "PillSuccess", "danger": "PillDanger"}.get(
            kind, "Badge"
        )
    )
    label.setAlignment(Qt.AlignmentFlag.AlignCenter)
    return label


class KeyValueRow(QWidget):
    def __init__(self, key: str, value: str = "-", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(10)
        self.key = QLabel(key)
        self.key.setObjectName("Muted")
        self.value = QLabel(value)
        self.value.setObjectName("Mono")
        self.value.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.value.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        row.addWidget(self.key)
        row.addStretch(1)
        row.addWidget(self.value)

    def set(self, text: str, color: str | None = None) -> None:
        self.value.setText(text)
        self.value.setStyleSheet(f"color: {color};" if color else "")


class LogConsole(QPlainTextEdit):
    """Monospaced, capped log view with optional timestamps."""

    def __init__(self, parent: QWidget | None = None, timestamps: bool = False) -> None:
        super().__init__(parent)
        self.setReadOnly(True)
        self.setMaximumBlockCount(3000)
        self.setPlaceholderText("Logs will appear here.")
        self._timestamps = timestamps

    def log(self, text: str) -> None:
        if self._timestamps:
            self.appendPlainText(f"[{time.strftime('%H:%M:%S')}] {text}")
        else:
            self.appendPlainText(text)
        self.verticalScrollBar().setValue(self.verticalScrollBar().maximum())


class EmptyState(QWidget):
    def __init__(self, title: str, subtitle: str = "", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.setSpacing(8)
        icon = QLabel("◎")
        icon.setStyleSheet(f"color: {theme.BORDER}; font-size: 42px;")
        icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        heading = QLabel(title)
        heading.setObjectName("H2")
        heading.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(icon)
        layout.addWidget(heading)
        if subtitle:
            sub = QLabel(subtitle)
            sub.setObjectName("Muted")
            sub.setAlignment(Qt.AlignmentFlag.AlignCenter)
            sub.setWordWrap(True)
            layout.addWidget(sub)


class VideoView(QWidget):
    """Aspect-fit video surface with bounding-box and status overlays."""

    clicked = Signal()

    def __init__(self, parent: QWidget | None = None, min_size: QSize = QSize(480, 300)) -> None:
        super().__init__(parent)
        self.setMinimumSize(min_size)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._image: QImage | None = None
        self._image_size: tuple[int, int] = (0, 0)
        self._detections: list[Detection] = []
        self._class_names: list[str] = []
        self._status = ""
        self._status_kind = "muted"
        self._placeholder_title = "No video"
        self._placeholder_subtitle = "Connect a source to begin"
        self._placeholder_icon = "◉"

    # ------------------------------------------------------------------ data
    def set_frame(self, frame_bgr: np.ndarray | None) -> None:
        if frame_bgr is None:
            self.clear_frame()
            return
        height, width = frame_bgr.shape[:2]
        bytes_per_line = int(frame_bgr.strides[0])
        image = QImage(
            frame_bgr.data, int(width), int(height), bytes_per_line, QImage.Format.Format_BGR888
        )
        self._image = image.copy()
        self._image_size = (int(width), int(height))
        self.update()

    def clear_frame(self) -> None:
        self._image = None
        self._image_size = (0, 0)
        self._detections = []
        self.update()

    def has_frame(self) -> bool:
        return self._image is not None

    def set_detections(self, detections: Sequence[Detection], class_names: Sequence[str]) -> None:
        self._detections = list(detections)
        self._class_names = list(class_names)
        self.update()

    def set_status(self, text: str, kind: str = "muted") -> None:
        self._status = text
        self._status_kind = kind
        self.update()

    def set_placeholder(self, title: str, subtitle: str = "", icon: str = "◉") -> None:
        self._placeholder_title = title
        self._placeholder_subtitle = subtitle
        self._placeholder_icon = icon
        self.update()

    # ----------------------------------------------------------------- paint
    def _image_rect(self) -> QRectF:
        if self._image is None:
            return QRectF()
        iw, ih = self._image_size
        available = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        scale = min(available.width() / max(1, iw), available.height() / max(1, ih))
        w, h = iw * scale, ih * scale
        return QRectF(
            available.x() + (available.width() - w) / 2,
            available.y() + (available.height() - h) / 2,
            w,
            h,
        )

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt API
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        rect = QRectF(self.rect())
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#080B10"))
        painter.drawRoundedRect(rect, 10, 10)

        if self._image is None:
            self._paint_placeholder(painter, rect)
        else:
            target = self._image_rect()
            painter.drawImage(target, self._image)
            self._paint_detections(painter, target)
            painter.setPen(QPen(QColor(theme.BORDER), 1))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(target, 4, 4)

        if self._status:
            self._paint_status(painter, rect)
        painter.end()

    def _paint_placeholder(self, painter: QPainter, rect: QRectF) -> None:
        painter.setPen(QColor("#2A3546"))
        icon_font = QFont(theme.FONT_FAMILY)
        icon_font.setPointSize(36)
        painter.setFont(icon_font)
        painter.drawText(
            QRectF(rect.x(), rect.y() + rect.height() / 2 - 58, rect.width(), 60),
            Qt.AlignmentFlag.AlignCenter,
            self._placeholder_icon,
        )
        title_font = QFont(theme.FONT_FAMILY)
        title_font.setPointSize(11)
        title_font.setWeight(QFont.Weight.DemiBold)
        painter.setFont(title_font)
        painter.setPen(QColor(theme.TEXT_MUTED))
        painter.drawText(
            QRectF(rect.x(), rect.y() + rect.height() / 2 + 2, rect.width(), 24),
            Qt.AlignmentFlag.AlignCenter,
            self._placeholder_title,
        )
        if self._placeholder_subtitle:
            sub_font = QFont(theme.FONT_FAMILY)
            sub_font.setPointSize(9)
            painter.setFont(sub_font)
            painter.setPen(QColor(theme.TEXT_DIM))
            painter.drawText(
                QRectF(rect.x() + 30, rect.y() + rect.height() / 2 + 28, rect.width() - 60, 42),
                Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop,
                self._placeholder_subtitle,
            )

    def _paint_detections(self, painter: QPainter, target: QRectF) -> None:
        if not self._detections or self._image_size == (0, 0):
            return
        iw, ih = self._image_size
        sx, sy = target.width() / iw, target.height() / ih
        label_font = QFont(theme.FONT_FAMILY)
        label_font.setPointSize(8)
        label_font.setWeight(QFont.Weight.DemiBold)
        painter.setFont(label_font)
        metrics = painter.fontMetrics()
        for detection in self._detections:
            color = QColor(class_color(detection.label_id))
            box = QRectF(
                target.x() + detection.x1 * sx,
                target.y() + detection.y1 * sy,
                max(2.0, (detection.x2 - detection.x1) * sx),
                max(2.0, (detection.y2 - detection.y1) * sy),
            )
            painter.setPen(QPen(color, 2))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(box, 3, 3)
            name = (
                self._class_names[detection.label_id]
                if 0 <= detection.label_id < len(self._class_names)
                else f"class {detection.label_id}"
            )
            text = f"{name} {detection.confidence:.0%}"
            text_w = metrics.horizontalAdvance(text) + 12
            text_h = metrics.height() + 4
            chip = QRectF(box.x(), box.y() - text_h - 2, text_w, text_h)
            if chip.y() < target.y():
                chip.moveTop(box.y() + 2)
            if chip.right() > target.right():
                chip.moveLeft(max(target.left(), target.right() - text_w))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(color)
            painter.drawRoundedRect(chip, 3, 3)
            painter.setPen(QColor("#08131A"))
            painter.drawText(chip.adjusted(6, 0, -6, 0), Qt.AlignmentFlag.AlignVCenter, text)

    def _paint_status(self, painter: QPainter, rect: QRectF) -> None:
        colors = {
            "live": theme.SUCCESS,
            "error": theme.DANGER,
            "warn": theme.WARNING,
            "muted": theme.TEXT_MUTED,
        }
        color = QColor(colors.get(self._status_kind, theme.TEXT_MUTED))
        font = QFont(theme.FONT_FAMILY)
        font.setPointSize(8)
        font.setWeight(QFont.Weight.DemiBold)
        painter.setFont(font)
        width = painter.fontMetrics().horizontalAdvance(self._status) + 22
        chip = QRectF(rect.x() + 12, rect.y() + 12, width, 22)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(10, 14, 20, 210))
        painter.drawRoundedRect(chip, 11, 11)
        painter.setBrush(color)
        painter.drawEllipse(QRectF(chip.x() + 8, chip.y() + 8, 6, 6))
        painter.setPen(color)
        painter.drawText(chip.adjusted(20, 0, -8, 0), Qt.AlignmentFlag.AlignVCenter, self._status)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()
        super().mouseReleaseEvent(event)


class StatTile(QFrame):
    """Compact metric tile used on dashboards."""

    def __init__(self, label: str, value: str = "0", hint: str = "", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("CardAlt")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(2)
        self._label = QLabel(label.upper())
        self._label.setObjectName("Dim")
        self._value = QLabel(value)
        self._value.setStyleSheet(f"font-size: 18px; font-weight: 700; color: {theme.TEXT};")
        layout.addWidget(self._label)
        layout.addWidget(self._value)
        if hint:
            hint_label = QLabel(hint)
            hint_label.setObjectName("Dim")
            layout.addWidget(hint_label)

    def set_value(self, value: str, color: str | None = None) -> None:
        self._value.setText(value)
        self._value.setStyleSheet(
            f"font-size: 18px; font-weight: 700; color: {color or theme.TEXT};"
        )
