"""Dark studio theme: palette constants and Qt stylesheet."""

from __future__ import annotations

from PySide6.QtGui import QColor, QFont
from PySide6.QtWidgets import QApplication

# Design tokens -------------------------------------------------------------
BG = "#0E1116"
PANEL = "#151A22"
PANEL_ALT = "#1B212B"
ELEVATED = "#222A36"
BORDER = "#2A3341"
BORDER_SOFT = "#222A36"
TEXT = "#E8EDF5"
TEXT_MUTED = "#93A0B4"
TEXT_DIM = "#657184"
ACCENT = "#4CC9F0"
ACCENT_DARK = "#1E7C99"
ACCENT_SOFT = "#123543"
SUCCESS = "#43D19E"
WARNING = "#F9C74F"
DANGER = "#F26D6D"
PURPLE = "#B58CFF"

FONT_FAMILY = "Segoe UI"
MONO_FAMILY = "Cascadia Mono"

STYLESHEET = f"""
* {{
    font-family: "{FONT_FAMILY}";
    outline: none;
}}
QMainWindow, QWidget {{
    background-color: {BG};
    color: {TEXT};
}}
QWidget#Root {{
    background-color: {BG};
}}
QFrame#Card {{
    background-color: {PANEL};
    border: 1px solid {BORDER_SOFT};
    border-radius: 12px;
}}
QFrame#CardAlt {{
    background-color: {PANEL_ALT};
    border: 1px solid {BORDER_SOFT};
    border-radius: 12px;
}}
QFrame#HeaderBar {{
    background-color: {PANEL};
    border-bottom: 1px solid {BORDER_SOFT};
}}
QLabel {{
    background: transparent;
    color: {TEXT};
}}
QLabel#H1 {{
    font-size: 20px;
    font-weight: 700;
    letter-spacing: 0.5px;
}}
QLabel#H2 {{
    font-size: 13px;
    font-weight: 700;
    color: {TEXT};
    letter-spacing: 0.3px;
}}
QLabel#Muted {{
    color: {TEXT_MUTED};
    font-size: 12px;
}}
QLabel#Dim {{
    color: {TEXT_DIM};
    font-size: 11px;
}}
QLabel#Brand {{
    font-size: 15px;
    font-weight: 800;
    letter-spacing: 2px;
    color: {TEXT};
}}
QLabel#Accent {{
    color: {ACCENT};
    font-weight: 600;
}}
QLabel#Success {{ color: {SUCCESS}; }}
QLabel#Warning {{ color: {WARNING}; }}
QLabel#Danger  {{ color: {DANGER}; }}
QLabel#Mono {{
    font-family: "{MONO_FAMILY}", "Consolas", monospace;
    font-size: 11px;
}}
QLabel#Badge {{
    background-color: {ELEVATED};
    border: 1px solid {BORDER};
    border-radius: 9px;
    padding: 3px 9px;
    color: {TEXT_MUTED};
    font-size: 11px;
}}
QLabel#BadgeAccent {{
    background-color: {ACCENT_SOFT};
    border: 1px solid {ACCENT_DARK};
    border-radius: 9px;
    padding: 3px 9px;
    color: {ACCENT};
    font-size: 11px;
    font-weight: 600;
}}
QLabel#PillSuccess {{
    background-color: #12332A;
    border: 1px solid #1E5C47;
    border-radius: 9px;
    padding: 3px 9px;
    color: {SUCCESS};
    font-size: 11px;
    font-weight: 600;
}}
QLabel#PillDanger {{
    background-color: #3A1A1D;
    border: 1px solid #6E2B30;
    border-radius: 9px;
    padding: 3px 9px;
    color: {DANGER};
    font-size: 11px;
    font-weight: 600;
}}
QPushButton {{
    background-color: {ELEVATED};
    color: {TEXT};
    border: 1px solid {BORDER};
    border-radius: 8px;
    padding: 7px 14px;
    font-size: 12px;
    font-weight: 600;
}}
QPushButton:hover {{ background-color: #2A3442; border-color: #3A4759; }}
QPushButton:pressed {{ background-color: #1E2632; }}
QPushButton:disabled {{ color: {TEXT_DIM}; background-color: #191F28; border-color: {BORDER_SOFT}; }}
QPushButton#Primary {{
    background-color: {ACCENT};
    color: #04222B;
    border: 1px solid {ACCENT};
}}
QPushButton#Primary:hover {{ background-color: #6FD6F5; border-color: #6FD6F5; }}
QPushButton#Primary:pressed {{ background-color: #37B4DA; }}
QPushButton#Primary:disabled {{ background-color: #23404A; color: #6C8791; border-color: #23404A; }}
QPushButton#Danger {{
    background-color: #3A1A1D;
    color: {DANGER};
    border: 1px solid #6E2B30;
}}
QPushButton#Danger:hover {{ background-color: #4A2024; }}
QPushButton#Danger:disabled {{
    background-color: #241417;
    color: #7A4A4E;
    border-color: #3A2226;
}}
QPushButton#Ghost {{
    background-color: transparent;
    border: 1px solid {BORDER};
    color: {TEXT_MUTED};
}}
QPushButton#Ghost:hover {{ color: {TEXT}; border-color: #46556B; background-color: #1A212B; }}
QPushButton#Ghost:disabled {{ color: #4D5766; border-color: {BORDER_SOFT}; background: transparent; }}
QPushButton#Icon {{
    padding: 5px 9px;
    font-size: 14px;
    background: transparent;
    border: 1px solid transparent;
    color: {TEXT_MUTED};
}}
QPushButton#Icon:hover {{ background-color: {ELEVATED}; color: {TEXT}; }}
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {{
    background-color: {PANEL_ALT};
    color: {TEXT};
    border: 1px solid {BORDER};
    border-radius: 8px;
    padding: 7px 10px;
    font-size: 12px;
    selection-background-color: {ACCENT_DARK};
}}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{
    border-color: {ACCENT_DARK};
}}
QLineEdit:disabled, QSpinBox:disabled, QComboBox:disabled {{
    color: {TEXT_DIM};
    background-color: #12171E;
}}
QLineEdit#Mono {{ font-family: "{MONO_FAMILY}", "Consolas", monospace; }}
QComboBox::drop-down {{ border: none; width: 22px; }}
QComboBox QAbstractItemView {{
    background-color: {PANEL_ALT};
    color: {TEXT};
    border: 1px solid {BORDER};
    selection-background-color: {ACCENT_SOFT};
    selection-color: {ACCENT};
    padding: 4px;
    outline: none;
}}
QSpinBox::up-button, QSpinBox::down-button,
QDoubleSpinBox::up-button, QDoubleSpinBox::down-button {{
    background: transparent;
    border: none;
    width: 16px;
}}
QCheckBox {{
    color: {TEXT};
    spacing: 8px;
    font-size: 12px;
}}
QCheckBox::indicator {{
    width: 16px; height: 16px;
    border-radius: 4px;
    border: 1px solid {BORDER};
    background: {PANEL_ALT};
}}
QCheckBox::indicator:checked {{
    background-color: {ACCENT};
    border-color: {ACCENT};
}}
QTabWidget::pane {{
    border: none;
    background: {BG};
}}
QTabBar {{
    background: transparent;
}}
QTabBar::tab {{
    background: transparent;
    color: {TEXT_MUTED};
    padding: 10px 20px;
    margin-right: 4px;
    border: none;
    border-bottom: 2px solid transparent;
    font-size: 12px;
    font-weight: 600;
}}
QTabBar::tab:hover {{ color: {TEXT}; }}
QTabBar::tab:selected {{
    color: {ACCENT};
    border-bottom: 2px solid {ACCENT};
}}
QListWidget, QTreeWidget, QTableWidget {{
    background-color: {PANEL_ALT};
    border: 1px solid {BORDER_SOFT};
    border-radius: 8px;
    padding: 4px;
    font-size: 12px;
    outline: none;
}}
QListWidget::item {{
    padding: 7px 8px;
    border-radius: 6px;
    color: {TEXT};
}}
QListWidget::item:hover {{ background-color: #232C39; }}
QListWidget::item:selected {{
    background-color: {ACCENT_SOFT};
    color: {ACCENT};
}}
QPlainTextEdit, QTextEdit {{
    background-color: #0B0F14;
    color: #C7D2E1;
    border: 1px solid {BORDER_SOFT};
    border-radius: 8px;
    padding: 8px;
    font-family: "{MONO_FAMILY}", "Consolas", monospace;
    font-size: 11px;
    selection-background-color: {ACCENT_DARK};
}}
QProgressBar {{
    background-color: {PANEL_ALT};
    border: 1px solid {BORDER_SOFT};
    border-radius: 7px;
    height: 12px;
    text-align: center;
    font-size: 10px;
    color: {TEXT};
}}
QProgressBar::chunk {{
    background-color: {ACCENT};
    border-radius: 6px;
}}
QSlider::groove:horizontal {{
    height: 5px;
    background: {ELEVATED};
    border-radius: 2px;
}}
QSlider::sub-page:horizontal {{
    background: {ACCENT};
    border-radius: 2px;
}}
QSlider::handle:horizontal {{
    background: {TEXT};
    width: 14px;
    height: 14px;
    margin: -5px 0;
    border-radius: 7px;
}}
QScrollBar:vertical {{
    background: transparent;
    width: 10px;
    margin: 2px;
}}
QScrollBar::handle:vertical {{
    background: #334052;
    border-radius: 4px;
    min-height: 28px;
}}
QScrollBar::handle:vertical:hover {{ background: #46566C; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; }}
QScrollBar:horizontal {{
    background: transparent;
    height: 10px;
    margin: 2px;
}}
QScrollBar::handle:horizontal {{
    background: #334052;
    border-radius: 4px;
    min-width: 28px;
}}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{ width: 0; }}
QSplitter::handle {{ background: transparent; }}
QSplitter::handle:horizontal {{ width: 10px; }}
QSplitter::handle:vertical {{ height: 10px; }}
QStatusBar {{
    background: {PANEL};
    color: {TEXT_MUTED};
    border-top: 1px solid {BORDER_SOFT};
    font-size: 11px;
}}
QStatusBar QLabel {{ padding: 0 8px; }}
QToolTip {{
    background-color: {ELEVATED};
    color: {TEXT};
    border: 1px solid {BORDER};
    padding: 5px 8px;
    border-radius: 4px;
}}
QMenu {{
    background-color: {PANEL_ALT};
    color: {TEXT};
    border: 1px solid {BORDER};
    border-radius: 8px;
    padding: 4px;
}}
QMenu::item {{ padding: 6px 22px 6px 12px; border-radius: 5px; }}
QMenu::item:selected {{ background-color: {ACCENT_SOFT}; color: {ACCENT}; }}
QMenu::separator {{ height: 1px; background: {BORDER}; margin: 4px 8px; }}
QDialog {{
    background-color: {BG};
}}
QGroupBox {{
    border: 1px solid {BORDER};
    border-radius: 10px;
    margin-top: 14px;
    padding: 12px 10px 8px 10px;
    font-weight: 600;
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    left: 12px;
    padding: 0 6px;
    color: {TEXT_MUTED};
}}
"""


def apply_theme(app: QApplication) -> None:
    app.setStyle("Fusion")
    font = QFont(FONT_FAMILY, 9)
    app.setFont(font)
    app.setStyleSheet(STYLESHEET)
    palette = app.palette()
    palette.setColor(palette.ColorRole.Window, QColor(BG))
    palette.setColor(palette.ColorRole.Base, QColor(PANEL))
    palette.setColor(palette.ColorRole.Text, QColor(TEXT))
    palette.setColor(palette.ColorRole.WindowText, QColor(TEXT))
    app.setPalette(palette)
