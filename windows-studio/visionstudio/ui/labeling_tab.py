"""Labeling tab: fast bounding-box annotation with auto-save."""

from __future__ import annotations

import logging

import cv2
from PySide6.QtCore import QSize, Qt, QTimer, Signal
from PySide6.QtGui import QAction, QColor, QIcon, QKeySequence, QPainter, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QAbstractItemView,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QMessageBox,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from ..core.labels import class_color
from ..core.project import Project, ProjectError
from . import theme
from .box_canvas import BoxCanvas
from .widgets import Card, badge

log = logging.getLogger(__name__)


def color_dot(color: str, size: int = 10) -> QIcon:
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor(color))
    painter.drawEllipse(0, 0, size, size)
    painter.end()
    return QIcon(pixmap)


class LabelingTab(QWidget):
    labelingChanged = Signal()
    imagesChanged = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.project: Project | None = None
        self._current_name: str = ""
        self._dirty = False
        self._loading = False
        self._build_ui()

        self._save_timer = QTimer(self)
        self._save_timer.setSingleShot(True)
        self._save_timer.setInterval(400)
        self._save_timer.timeout.connect(self.save_now)

        self._bind_shortcuts()

    # ------------------------------------------------------------------- UI
    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(22, 18, 22, 18)
        root.setSpacing(14)

        header = QHBoxLayout()
        titles = QVBoxLayout()
        titles.setSpacing(2)
        title = QLabel("Labeling")
        title.setObjectName("H1")
        subtitle = QLabel("Drag to draw a box. Click to select, drag edges to resize, Delete to remove.")
        subtitle.setObjectName("Muted")
        titles.addWidget(title)
        titles.addWidget(subtitle)
        header.addLayout(titles)
        header.addStretch(1)
        self.progress_badge = badge("0 / 0 labeled")
        header.addWidget(self.progress_badge, 0, Qt.AlignmentFlag.AlignTop)
        root.addLayout(header)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)
        splitter.addWidget(self._image_list_card())
        splitter.addWidget(self._canvas_card())
        splitter.addWidget(self._side_panel())
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setStretchFactor(2, 0)
        splitter.setSizes([240, 780, 300])
        root.addWidget(splitter, 1)

    def _image_list_card(self) -> Card:
        card = Card("Images")
        card.setMinimumWidth(210)
        card.setMaximumWidth(300)
        self.image_list = QListWidget()
        self.image_list.setIconSize(QSize(10, 10))
        self.image_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.image_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.image_list.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.image_list.setToolTip(
            "Click to open. Ctrl/Shift+click to select several, then Delete to remove.\n"
            "Right-click for actions."
        )
        self.image_list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.image_list.customContextMenuRequested.connect(self._image_list_menu)
        self.image_list.currentRowChanged.connect(self._on_image_selected)
        self.image_list.itemSelectionChanged.connect(self._on_image_selection_changed)
        delete_shortcut = QShortcut(QKeySequence(Qt.Key.Key_Delete), self.image_list)
        delete_shortcut.setContext(Qt.ShortcutContext.WidgetShortcut)
        delete_shortcut.activated.connect(self._remove_selected_images)
        backspace_shortcut = QShortcut(QKeySequence(Qt.Key.Key_Backspace), self.image_list)
        backspace_shortcut.setContext(Qt.ShortcutContext.WidgetShortcut)
        backspace_shortcut.activated.connect(self._remove_selected_images)
        select_all = QShortcut(QKeySequence.StandardKey.SelectAll, self.image_list)
        select_all.setContext(Qt.ShortcutContext.WidgetShortcut)
        select_all.activated.connect(self.image_list.selectAll)
        card.add(self.image_list, 1)
        self.image_count_label = QLabel("No project open")
        self.image_count_label.setObjectName("Dim")
        self.image_count_label.setWordWrap(True)
        card.add(self.image_count_label)
        self.remove_image_button = QPushButton("Remove selected")
        self.remove_image_button.setObjectName("Ghost")
        self.remove_image_button.setToolTip(
            "Remove the selected image(s) and their labels (Delete). Ctrl/Shift+click to select several."
        )
        self.remove_image_button.clicked.connect(self._remove_selected_images)
        self.remove_image_button.setEnabled(False)
        card.add(self.remove_image_button)
        return card

    def _canvas_card(self) -> Card:
        card = Card(None)
        toolbar = QHBoxLayout()
        toolbar.setSpacing(6)
        self.prev_button = QPushButton("‹")
        self.prev_button.setObjectName("Icon")
        self.prev_button.setToolTip("Previous image (A)")
        self.prev_button.clicked.connect(self.previous_image)
        self.next_button = QPushButton("›")
        self.next_button.setObjectName("Icon")
        self.next_button.setToolTip("Next image (D)")
        self.next_button.clicked.connect(self.next_image)
        self.image_name_label = QLabel("No image")
        self.image_name_label.setObjectName("H2")
        self.dims_label = QLabel("")
        self.dims_label.setObjectName("Dim")
        toolbar.addWidget(self.prev_button)
        toolbar.addWidget(self.next_button)
        toolbar.addSpacing(6)
        toolbar.addWidget(self.image_name_label)
        toolbar.addWidget(self.dims_label)
        toolbar.addStretch(1)
        self.save_state = QLabel("Saved")
        self.save_state.setObjectName("Dim")
        toolbar.addWidget(self.save_state)
        self.save_button = QPushButton("Save")
        self.save_button.setObjectName("Ghost")
        self.save_button.clicked.connect(self.save_now)
        toolbar.addWidget(self.save_button)
        card.add_layout(toolbar)

        self.canvas = BoxCanvas()
        self.canvas.boxesChanged.connect(self._on_boxes_changed)
        self.canvas.selectionChanged.connect(self._on_canvas_selection)
        card.add(self.canvas, 1)

        hint = QLabel(
            "Shortcuts:  A / D  previous-next   •   1-9  class   •   Delete  remove box   •   Ctrl+S  save"
        )
        hint.setObjectName("Dim")
        card.add(hint)
        return card

    def _side_panel(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(14)

        classes_card = Card("Classes", "New boxes use the selected class")
        classes_card.setMinimumWidth(250)
        self.class_list = QListWidget()
        self.class_list.setMaximumHeight(150)
        self.class_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.class_list.currentRowChanged.connect(self._on_class_selected)
        classes_card.add(self.class_list)
        class_buttons = QHBoxLayout()
        class_buttons.setSpacing(6)
        add_button = QPushButton("+ Add")
        add_button.setObjectName("Ghost")
        add_button.clicked.connect(self._add_class)
        rename_button = QPushButton("Rename")
        rename_button.setObjectName("Ghost")
        rename_button.clicked.connect(self._rename_class)
        remove_button = QPushButton("−")
        remove_button.setObjectName("Danger")
        remove_button.setFixedWidth(36)
        remove_button.clicked.connect(self._remove_class)
        class_buttons.addWidget(add_button)
        class_buttons.addWidget(rename_button)
        class_buttons.addWidget(remove_button)
        classes_card.add_layout(class_buttons)
        layout.addWidget(classes_card)

        boxes_card = Card("Boxes in this image")
        self.box_list = QListWidget()
        self.box_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.box_list.currentRowChanged.connect(self._on_box_row_selected)
        boxes_card.add(self.box_list, 1)
        box_buttons = QHBoxLayout()
        box_buttons.setSpacing(6)
        self.delete_box_button = QPushButton("Delete box")
        self.delete_box_button.setObjectName("Ghost")
        self.delete_box_button.clicked.connect(self._delete_selected_box)
        self.clear_boxes_button = QPushButton("Clear")
        self.clear_boxes_button.setObjectName("Ghost")
        self.clear_boxes_button.clicked.connect(self._clear_boxes)
        box_buttons.addWidget(self.delete_box_button)
        box_buttons.addWidget(self.clear_boxes_button, 1)
        boxes_card.add_layout(box_buttons)
        layout.addWidget(boxes_card, 1)

        self.label_status = QLabel("Open a project to begin.")
        self.label_status.setObjectName("Dim")
        self.label_status.setWordWrap(True)
        layout.addWidget(self.label_status)
        return panel

    def _bind_shortcuts(self) -> None:
        def shortcut(keys: str, slot) -> None:
            sc = QShortcut(QKeySequence(keys), self)
            sc.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            sc.activated.connect(slot)

        shortcut("A", self.previous_image)
        shortcut("D", self.next_image)
        shortcut("Ctrl+S", self.save_now)
        for digit in range(1, 10):
            shortcut(str(digit), lambda index=digit - 1: self._activate_class(index))

    # --------------------------------------------------------------- project
    def set_project(self, project: Project | None) -> None:
        self.save_now()
        self.project = project
        self._current_name = ""
        self._dirty = False
        self.image_list.clear()
        self.class_list.clear()
        self.box_list.clear()
        self.canvas.set_image(None)
        self.canvas.set_class_names(project.classes if project else [])
        self.image_name_label.setText("No image")
        self.dims_label.setText("")
        self.remove_image_button.setEnabled(False)
        if project is None:
            self.image_count_label.setText("No project open")
            self.progress_badge.setText("0 / 0 labeled")
            self.label_status.setText("Open a project to begin.")
            return
        self._refresh_classes()
        self._refresh_image_list()
        if project.images:
            self.image_list.setCurrentRow(0)
        self._refresh_progress()

    def _refresh_image_list(self) -> None:
        if self.project is None:
            return
        self._loading = True
        current = self._current_name
        self.image_list.clear()
        for name in self.project.images:
            item = QListWidgetItem(name)
            labeled = self.project.is_labeled(name)
            item.setIcon(color_dot(theme.SUCCESS if labeled else theme.BORDER, 8))
            item.setToolTip("Labeled" if labeled else "Not labeled yet")
            self.image_list.addItem(item)
        self._loading = False
        self.image_count_label.setText(f"{len(self.project.images)} images collected")
        if current:
            names = self.project.images
            if current in names:
                row = names.index(current)
                self._loading = True
                self.image_list.setCurrentRow(row)
                self._loading = False

    def _refresh_progress(self) -> None:
        if self.project is None:
            self.progress_badge.setText("0 / 0 labeled")
            return
        stats = self.project.stats()
        self.progress_badge.setText(f"{stats.labeled_images} / {stats.total_images} labeled")
        self.label_status.setText(
            f"{stats.total_boxes} boxes in this project.\n"
            "Tip: keep boxes tight, include partially visible objects, and use consistent class names."
        )

    def _on_image_selected(self, row: int) -> None:
        if self._loading or self.project is None:
            return
        self.save_now()
        images = self.project.images
        if not 0 <= row < len(images):
            self.canvas.set_image(None)
            self._current_name = ""
            self.image_name_label.setText("No image")
            self.dims_label.setText("")
            return
        name = images[row]
        try:
            path = self.project.image_path(name)
            frame = cv2.imread(str(path))
            if frame is None:
                raise ProjectError(f"Cannot decode image: {name}")
            boxes = self.project.load_boxes(name)
        except (ProjectError, OSError) as exc:
            QMessageBox.warning(self, "Cannot open image", str(exc))
            return
        self._current_name = name
        self._dirty = False
        self.canvas.set_image(frame, boxes, self.project.classes)
        height, width = frame.shape[:2]
        self.image_name_label.setText(name)
        self.dims_label.setText(f"{width} × {height}")
        self.save_state.setText("Saved" if self.project.is_labeled(name) else "No labels yet")
        self.save_state.setStyleSheet(f"color: {theme.SUCCESS};" if self.project.is_labeled(name) else "")
        self.remove_image_button.setEnabled(True)
        self._refresh_box_list()
        self._refresh_progress()

    # ---------------------------------------------------------------- classes
    def _refresh_classes(self) -> None:
        if self.project is None:
            return
        self._loading = True
        current = self.class_list.currentRow()
        self.class_list.clear()
        for index, name in enumerate(self.project.classes):
            item = QListWidgetItem(f"{index + 1}.  {name}")
            item.setIcon(color_dot(class_color(index), 10))
            self.class_list.addItem(item)
        if 0 <= current < self.class_list.count():
            self.class_list.setCurrentRow(current)
        elif self.class_list.count():
            self.class_list.setCurrentRow(0)
        self._loading = False
        self.canvas.set_class_names(self.project.classes)
        self._on_class_selected(self.class_list.currentRow())

    def _on_class_selected(self, row: int) -> None:
        if row < 0:
            return
        self.canvas.set_current_label(row)

    def _activate_class(self, index: int) -> None:
        if self.class_list.count() > index:
            self.class_list.setCurrentRow(index)

    def _add_class(self) -> None:
        if self.project is None:
            return
        name, ok = QInputDialog.getText(self, "New class", "Class name:", text="")
        if not ok or not name.strip():
            return
        try:
            self.project.add_class(name)
        except ProjectError as exc:
            QMessageBox.warning(self, "Cannot add class", str(exc))
            return
        self._refresh_classes()
        self._refresh_progress()
        self.labelingChanged.emit()

    def _rename_class(self) -> None:
        if self.project is None:
            return
        row = self.class_list.currentRow()
        if not 0 <= row < len(self.project.classes):
            return
        name, ok = QInputDialog.getText(
            self, "Rename class", "New name:", text=self.project.classes[row]
        )
        if not ok or not name.strip():
            return
        try:
            self.project.rename_class(row, name)
        except ProjectError as exc:
            QMessageBox.warning(self, "Cannot rename", str(exc))
            return
        self._refresh_classes()
        self.canvas.update()

    def _remove_class(self) -> None:
        if self.project is None:
            return
        row = self.class_list.currentRow()
        if not 0 <= row < len(self.project.classes):
            return
        name = self.project.classes[row]
        if len(self.project.classes) <= 1:
            QMessageBox.warning(self, "Cannot remove", "A project needs at least one class.")
            return
        confirm = QMessageBox.question(
            self,
            "Remove class",
            f"Remove '{name}' and delete every box using it?\nThis cannot be undone.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        if confirm != QMessageBox.StandardButton.Yes:
            return
        try:
            self.project.remove_class(row, delete_boxes=True)
        except ProjectError as exc:
            QMessageBox.warning(self, "Cannot remove class", str(exc))
            return
        self._refresh_classes()
        self._reload_current_image()
        self.labelingChanged.emit()

    # ------------------------------------------------------------------ boxes
    def _refresh_box_list(self) -> None:
        self._loading = True
        self.box_list.clear()
        for index, box in enumerate(self.canvas.boxes()):
            name = (
                self.project.classes[box.label_id]
                if self.project and 0 <= box.label_id < len(self.project.classes)
                else f"class {box.label_id}"
            )
            item = QListWidgetItem(
                f"{index + 1}.  {name}    {int(box.width)}×{int(box.height)} px"
            )
            item.setIcon(color_dot(class_color(box.label_id), 9))
            self.box_list.addItem(item)
        self._loading = False
        selected = self.canvas.selected_index()
        if 0 <= selected < self.box_list.count():
            self._loading = True
            self.box_list.setCurrentRow(selected)
            self._loading = False

    def _on_boxes_changed(self) -> None:
        if self._loading:
            return
        self._dirty = True
        self.save_state.setText("Unsaved…")
        self.save_state.setStyleSheet(f"color: {theme.WARNING};")
        self._save_timer.start()
        self._refresh_box_list()

    def _on_canvas_selection(self, index: int) -> None:
        if self._loading:
            return
        self._loading = True
        if 0 <= index < self.box_list.count():
            self.box_list.setCurrentRow(index)
        else:
            self.box_list.clearSelection()
        self._loading = False

    def _on_box_row_selected(self, row: int) -> None:
        if self._loading:
            return
        self.canvas.select_box(row)

    def _delete_selected_box(self) -> None:
        self.canvas.delete_selected()

    def _clear_boxes(self) -> None:
        if not self.canvas.boxes():
            return
        confirm = QMessageBox.question(
            self,
            "Clear boxes",
            "Remove every box on this image?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        if confirm == QMessageBox.StandardButton.Yes:
            self.canvas.clear_boxes()

    # ------------------------------------------------------------------- save
    def save_now(self) -> None:
        self._save_timer.stop()
        if not self._dirty or self.project is None or not self._current_name:
            return
        try:
            self.project.save_boxes(self._current_name, self.canvas.boxes())
        except (ProjectError, OSError) as exc:
            QMessageBox.warning(self, "Cannot save labels", str(exc))
            return
        self._dirty = False
        self.save_state.setText("Saved")
        self.save_state.setStyleSheet(f"color: {theme.SUCCESS};")
        self._refresh_image_list_item(self._current_name)
        self._refresh_progress()
        self.labelingChanged.emit()

    def _refresh_image_list_item(self, name: str) -> None:
        if self.project is None:
            return
        images = self.project.images
        if name not in images:
            return
        row = images.index(name)
        item = self.image_list.item(row)
        if item is None:
            return
        labeled = self.project.is_labeled(name)
        item.setIcon(color_dot(theme.SUCCESS if labeled else theme.BORDER, 8))
        item.setToolTip("Labeled" if labeled else "Not labeled yet")

    def flush(self) -> None:
        self.save_now()

    # ------------------------------------------------------------------- nav
    def previous_image(self) -> None:
        row = self.image_list.currentRow()
        if row > 0:
            self.image_list.setCurrentRow(row - 1)

    def next_image(self) -> None:
        row = self.image_list.currentRow()
        if 0 <= row < self.image_list.count() - 1:
            self.image_list.setCurrentRow(row + 1)

    def _reload_current_image(self) -> None:
        if self.project is None or not self._current_name:
            return
        name = self._current_name
        if name not in self.project.images:
            return
        row = self.project.images.index(name)
        self._current_name = ""
        self._dirty = False
        self._on_image_selected(row)

    def _remove_current_image(self) -> None:
        self._remove_selected_images()

    def _selected_image_names(self) -> list[str]:
        if self.project is None:
            return []
        names: list[str] = []
        for item in self.image_list.selectedItems():
            row = self.image_list.row(item)
            if 0 <= row < len(self.project.images):
                names.append(self.project.images[row])
        return names

    def _on_image_selection_changed(self) -> None:
        count = len(self.image_list.selectedItems())
        self.remove_image_button.setEnabled(count > 0)
        self.remove_image_button.setText(
            "Remove selected" if count <= 1 else f"Remove {count} images"
        )

    def _image_list_menu(self, position) -> None:
        if self.project is None or not self.project.images:
            return
        item = self.image_list.itemAt(position)
        if item is not None and not item.isSelected():
            # Right-clicking an unselected row targets that row (standard list behavior).
            self.image_list.clearSelection()
            self.image_list.setCurrentItem(item)
        menu = QMenu(self)
        count = len(self.image_list.selectedItems())
        remove = QAction(
            "Remove selected image" if count <= 1 else f"Remove {count} selected images",
            self,
        )
        remove.setEnabled(count > 0)
        remove.triggered.connect(self._remove_selected_images)
        menu.addAction(remove)
        menu.addSeparator()
        select_all = QAction("Select all images", self)
        select_all.setEnabled(self.image_list.count() > 0)
        select_all.triggered.connect(self.image_list.selectAll)
        menu.addAction(select_all)
        menu.exec(self.image_list.mapToGlobal(position))

    def _remove_selected_images(self) -> None:
        if self.project is None:
            return
        names = self._selected_image_names()
        if not names:
            return
        if len(names) == 1:
            question = f"Remove '{names[0]}' and its annotations from the project?"
        else:
            question = f"Remove {len(names)} selected images and their annotations?"
        confirm = QMessageBox.question(
            self,
            "Remove images",
            question + "\nThis cannot be undone.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        if confirm != QMessageBox.StandardButton.Yes:
            return

        first_row = min(self.image_list.row(item) for item in self.image_list.selectedItems())
        # Cancel a pending auto-save: the current image may be about to disappear.
        self._dirty = False
        self._save_timer.stop()
        self.project.delete_images(names)

        remaining = self.project.images
        self._current_name = ""
        self._refresh_image_list()
        self._refresh_progress()
        self.imagesChanged.emit()

        if remaining:
            row = min(first_row, len(remaining) - 1)
            self.image_list.setCurrentRow(row)
            self.image_list.setFocus()
        else:
            self.canvas.set_image(None)
            self.canvas.set_class_names(self.project.classes)
            self.image_name_label.setText("No image")
            self.dims_label.setText("")
            self.box_list.clear()
            self.save_state.setText("Saved")
            self.save_state.setStyleSheet("")

    def on_images_added(self) -> None:
        self._refresh_image_list()
        self._refresh_progress()
