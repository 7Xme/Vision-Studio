"""Interactive bounding-box canvas: draw, move, resize, delete."""

from __future__ import annotations

from typing import Sequence

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QAction, QColor, QFont, QImage, QPainter, QPen
from PySide6.QtWidgets import QMenu, QSizePolicy, QWidget

from ..core.geometry import Box
from ..core.labels import class_color
from . import theme

HANDLE_PX = 9
MIN_BOX_PX = 4


class BoxCanvas(QWidget):
    boxesChanged = Signal()
    selectionChanged = Signal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(420, 300)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMouseTracking(True)
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.customContextMenuRequested.connect(self._context_menu)

        self._image: QImage | None = None
        self._image_size: tuple[int, int] = (0, 0)
        self._boxes: list[Box] = []
        self._class_names: list[str] = []
        self._current_label = 0
        self._selected = -1
        self._draft: Box | None = None

        self._drag_mode: str | None = None
        self._drag_handle = ""
        self._drag_start = QPointF()
        self._drag_origin: Box | None = None
        self._drag_changed = False

    # ------------------------------------------------------------------ data
    def set_image(
        self,
        frame_bgr: np.ndarray | None,
        boxes: Sequence[Box] | None = None,
        class_names: Sequence[str] | None = None,
        keep_label: bool = True,
    ) -> None:
        if frame_bgr is None:
            self._image = None
            self._image_size = (0, 0)
        else:
            height, width = frame_bgr.shape[:2]
            image = QImage(
                frame_bgr.data,
                int(width),
                int(height),
                int(frame_bgr.strides[0]),
                QImage.Format.Format_BGR888,
            )
            self._image = image.copy()
            self._image_size = (int(width), int(height))
        self._boxes = list(boxes or [])
        if class_names is not None:
            self._class_names = list(class_names)
        self._selected = -1 if not self._boxes else min(self._selected, len(self._boxes) - 1)
        self._draft = None
        self._drag_mode = None
        if self._current_label >= len(self._class_names):
            self._current_label = 0
        self.selectionChanged.emit(self._selected)
        self.update()

    def set_boxes(self, boxes: Sequence[Box]) -> None:
        self._boxes = list(boxes)
        self._selected = -1 if not self._boxes else min(self._selected, len(self._boxes) - 1)
        self.selectionChanged.emit(self._selected)
        self.update()

    def boxes(self) -> list[Box]:
        return list(self._boxes)

    def selected_index(self) -> int:
        return self._selected

    def set_class_names(self, names: Sequence[str]) -> None:
        self._class_names = list(names)
        if self._current_label >= len(self._class_names):
            self._current_label = 0
        self.update()

    def set_current_label(self, label_id: int) -> None:
        if self._class_names:
            self._current_label = min(max(0, label_id), len(self._class_names) - 1)
        self.update()

    @property
    def current_label(self) -> int:
        return self._current_label

    def has_image(self) -> bool:
        return self._image is not None

    # -------------------------------------------------------------- selection
    def select_box(self, index: int) -> None:
        self._selected = index if 0 <= index < len(self._boxes) else -1
        self.selectionChanged.emit(self._selected)
        self.update()

    def delete_selected(self) -> None:
        if 0 <= self._selected < len(self._boxes):
            self._boxes.pop(self._selected)
            self._selected = min(self._selected, len(self._boxes) - 1)
            self.selectionChanged.emit(self._selected)
            self.boxesChanged.emit()
            self.update()

    def clear_boxes(self) -> None:
        if not self._boxes:
            return
        self._boxes.clear()
        self._selected = -1
        self.selectionChanged.emit(-1)
        self.boxesChanged.emit()
        self.update()

    def set_selected_label(self, label_id: int) -> None:
        if 0 <= self._selected < len(self._boxes):
            self._boxes[self._selected].label_id = label_id
            self.boxesChanged.emit()
            self.update()

    # ------------------------------------------------------------- transforms
    def _target_rect(self) -> QRectF:
        rect = QRectF(self.rect()).adjusted(6, 6, -6, -6)
        if self._image is None:
            return rect
        iw, ih = self._image_size
        scale = min(rect.width() / max(1, iw), rect.height() / max(1, ih))
        width, height = iw * scale, ih * scale
        return QRectF(
            rect.x() + (rect.width() - width) / 2,
            rect.y() + (rect.height() - height) / 2,
            width,
            height,
        )

    def _image_pos(self, pos: QPointF) -> tuple[float, float] | None:
        target = self._target_rect()
        if target.width() <= 0 or target.height() <= 0:
            return None
        if not target.contains(pos):
            return None
        iw, ih = self._image_size
        return (
            (pos.x() - target.x()) * iw / target.width(),
            (pos.y() - target.y()) * ih / target.height(),
        )

    def _box_rect(self, box: Box) -> QRectF:
        target = self._target_rect()
        iw, ih = self._image_size
        sx, sy = target.width() / max(1, iw), target.height() / max(1, ih)
        return QRectF(
            target.x() + box.x1 * sx,
            target.y() + box.y1 * sy,
            max(1.0, (box.x2 - box.x1) * sx),
            max(1.0, (box.y2 - box.y1) * sy),
        )

    def _handle_at(self, pos: QPointF) -> str:
        if not (0 <= self._selected < len(self._boxes)):
            return ""
        rect = self._box_rect(self._boxes[self._selected])
        half = HANDLE_PX / 2 + 2
        points = {
            "nw": rect.topLeft(),
            "ne": rect.topRight(),
            "sw": rect.bottomLeft(),
            "se": rect.bottomRight(),
        }
        for name, point in points.items():
            if abs(pos.x() - point.x()) <= half and abs(pos.y() - point.y()) <= half:
                return name
        return ""

    def _box_at(self, pos: QPointF) -> int:
        image_pos = self._image_pos(pos)
        if image_pos is None:
            return -1
        for index in range(len(self._boxes) - 1, -1, -1):
            if self._boxes[index].contains(*image_pos):
                return index
        return -1

    # ------------------------------------------------------------------ mouse
    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() != Qt.MouseButton.LeftButton or self._image is None:
            return super().mousePressEvent(event)
        pos = event.position()
        self.setFocus()
        handle = self._handle_at(pos)
        if handle:
            self._drag_mode = "resize"
            self._drag_handle = handle
            self._drag_start = pos
            self._drag_origin = Box(
                self._boxes[self._selected].label_id,
                self._boxes[self._selected].x1,
                self._boxes[self._selected].y1,
                self._boxes[self._selected].x2,
                self._boxes[self._selected].y2,
            )
            self._drag_changed = False
            return

        index = self._box_at(pos)
        if index >= 0:
            self._selected = index
            self._drag_mode = "move"
            self._drag_start = pos
            origin = self._boxes[index]
            self._drag_origin = Box(origin.label_id, origin.x1, origin.y1, origin.x2, origin.y2)
            self._drag_changed = False
            self.selectionChanged.emit(index)
            self.update()
            return

        image_pos = self._image_pos(pos)
        if image_pos is None:
            self._selected = -1
            self.selectionChanged.emit(-1)
            self.update()
            return
        self._selected = -1
        self.selectionChanged.emit(-1)
        x, y = image_pos
        self._draft = Box(self._current_label, x, y, x, y)
        self._drag_mode = "new"
        self._drag_start = pos
        self._drag_changed = False
        self.update()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        pos = event.position()
        if self._drag_mode is None:
            handle = self._handle_at(pos)
            if handle in ("nw", "se"):
                self.setCursor(Qt.CursorShape.SizeFDiagCursor)
            elif handle in ("ne", "sw"):
                self.setCursor(Qt.CursorShape.SizeBDiagCursor)
            elif self._box_at(pos) >= 0:
                self.setCursor(Qt.CursorShape.SizeAllCursor)
            elif self._image is not None:
                self.setCursor(Qt.CursorShape.CrossCursor)
            else:
                self.setCursor(Qt.CursorShape.ArrowCursor)
            return

        image_pos = self._image_pos(pos)
        if image_pos is None:
            return
        x, y = image_pos
        iw, ih = self._image_size
        x, y = min(max(0.0, x), float(iw)), min(max(0.0, y), float(ih))

        if self._drag_mode == "new" and self._draft is not None:
            self._draft.x2, self._draft.y2 = x, y
            self._draft.normalize_order()
            self._draft.clamp(iw, ih)
        elif self._drag_mode == "move" and self._drag_origin and self._selected >= 0:
            target = self._target_rect()
            dx = (pos.x() - self._drag_start.x()) * iw / max(1.0, target.width())
            dy = (pos.y() - self._drag_start.y()) * ih / max(1.0, target.height())
            moved = self._drag_origin.translated(dx, dy).clamp(iw, ih)
            self._boxes[self._selected] = moved
        elif self._drag_mode == "resize" and self._drag_origin and self._selected >= 0:
            origin = self._drag_origin
            x1, y1, x2, y2 = origin.x1, origin.y1, origin.x2, origin.y2
            if "w" in self._drag_handle:
                x1 = x
            if "e" in self._drag_handle:
                x2 = x
            if "n" in self._drag_handle:
                y1 = y
            if "s" in self._drag_handle:
                y2 = y
            resized = Box(origin.label_id, x1, y1, x2, y2).clamp(iw, ih)
            self._boxes[self._selected] = resized
        self._drag_changed = True
        self.update()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if event.button() != Qt.MouseButton.LeftButton or self._drag_mode is None:
            return super().mouseReleaseEvent(event)
        if self._drag_mode == "new" and self._draft is not None:
            box = self._draft
            self._draft = None
            if box.width >= MIN_BOX_PX and box.height >= MIN_BOX_PX:
                self._boxes.append(box)
                self._selected = len(self._boxes) - 1
                self.selectionChanged.emit(self._selected)
                self._drag_changed = True
        mode = self._drag_mode
        changed = self._drag_changed
        self._drag_mode = None
        self._drag_handle = ""
        self._drag_origin = None
        self._drag_changed = False
        if changed:
            self.boxesChanged.emit()
        self.setCursor(Qt.CursorShape.CrossCursor if self._image is not None else Qt.CursorShape.ArrowCursor)
        self.update()
        if mode == "new" and not changed:
            self.update()

    def keyPressEvent(self, event) -> None:  # noqa: N802
        key = event.key()
        if key in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace) and self._selected >= 0:
            self.delete_selected()
            return
        if key == Qt.Key.Key_Escape:
            if self._drag_mode == "new":
                self._drag_mode = None
                self._draft = None
                self.update()
            elif self._selected >= 0:
                self._selected = -1
                self.selectionChanged.emit(-1)
                self.update()
            return
        if self._selected >= 0 and key in (
            Qt.Key.Key_Left,
            Qt.Key.Key_Right,
            Qt.Key.Key_Up,
            Qt.Key.Key_Down,
        ):
            step = 10.0 if event.modifiers() & Qt.KeyboardModifier.ShiftModifier else 1.0
            box = self._boxes[self._selected]
            dx = -step if key == Qt.Key.Key_Left else step if key == Qt.Key.Key_Right else 0.0
            dy = -step if key == Qt.Key.Key_Up else step if key == Qt.Key.Key_Down else 0.0
            iw, ih = self._image_size
            self._boxes[self._selected] = box.translated(dx, dy).clamp(iw, ih)
            self.boxesChanged.emit()
            self.update()
            return
        super().keyPressEvent(event)

    # ------------------------------------------------------------ context menu
    def _context_menu(self, position) -> None:
        if self._image is None:
            return
        index = self._box_at(QPointF(position))
        if index >= 0:
            self.select_box(index)
        menu = QMenu(self)
        if self._selected >= 0:
            delete = QAction("Delete box", self)
            delete.triggered.connect(self.delete_selected)
            menu.addAction(delete)
            classes = menu.addMenu("Change class")
            for class_id, name in enumerate(self._class_names):
                action = QAction(f"{class_id + 1}. {name}", self)
                action.triggered.connect(lambda _=False, cid=class_id: self.set_selected_label(cid))
                classes.addAction(action)
            menu.addSeparator()
        clear = QAction("Clear all boxes", self)
        clear.triggered.connect(self.clear_boxes)
        menu.addAction(clear)
        menu.exec(self.mapToGlobal(position))

    # ------------------------------------------------------------------- paint
    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        outer = QRectF(self.rect())
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#070A0F"))
        painter.drawRoundedRect(outer, 10, 10)

        if self._image is None:
            font = QFont(theme.FONT_FAMILY)
            font.setPointSize(10)
            painter.setFont(font)
            painter.setPen(QColor(theme.TEXT_DIM))
            painter.drawText(outer, Qt.AlignmentFlag.AlignCenter, "Select an image to start labeling")
            painter.end()
            return

        target = self._target_rect()
        painter.drawImage(target, self._image)
        painter.setClipping(True)
        painter.setClipRect(target)

        label_font = QFont(theme.FONT_FAMILY)
        label_font.setPointSize(8)
        label_font.setWeight(QFont.Weight.DemiBold)
        painter.setFont(label_font)
        metrics = painter.fontMetrics()

        for index, box in enumerate(self._boxes):
            rect = self._box_rect(box)
            color = QColor(class_color(box.label_id))
            selected = index == self._selected
            if selected:
                painter.setPen(QPen(QColor("#FFFFFF"), 2))
            else:
                painter.setPen(QPen(color, 2))
            painter.setBrush(QColor(color.red(), color.green(), color.blue(), 28))
            painter.drawRect(rect)
            name = (
                self._class_names[box.label_id]
                if 0 <= box.label_id < len(self._class_names)
                else f"class {box.label_id}"
            )
            text_w = metrics.horizontalAdvance(name) + 12
            text_h = metrics.height() + 3
            chip = QRectF(rect.x(), rect.y() - text_h, text_w, text_h)
            if chip.y() < target.y():
                chip.moveTop(rect.y())
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(color)
            painter.drawRect(chip)
            painter.setPen(QColor("#07131A"))
            painter.drawText(chip.adjusted(6, 0, -4, 0), Qt.AlignmentFlag.AlignVCenter, name)
            if selected:
                painter.setPen(QPen(QColor("#FFFFFF"), 1))
                painter.setBrush(QColor("#FFFFFF"))
                half = HANDLE_PX / 2
                for point in (
                    rect.topLeft(),
                    rect.topRight(),
                    rect.bottomLeft(),
                    rect.bottomRight(),
                ):
                    painter.drawRect(QRectF(point.x() - half, point.y() - half, HANDLE_PX, HANDLE_PX))

        if self._draft is not None:
            draft_rect = self._box_rect(self._draft)
            pen = QPen(QColor(theme.ACCENT), 2, Qt.PenStyle.DashLine)
            painter.setPen(pen)
            painter.setBrush(QColor(76, 201, 240, 30))
            painter.drawRect(draft_rect)

        painter.setClipping(False)
        painter.setPen(QPen(QColor(theme.BORDER), 1))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(target)
        painter.end()
