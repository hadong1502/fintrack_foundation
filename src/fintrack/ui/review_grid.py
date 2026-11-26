"""Label review grid: every labeled frame as a tile with its overlay and QC flags; approve, reject or relabel (#11)."""

from __future__ import annotations

from PySide6.QtCore import QEvent, QObject, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QImage, QKeyEvent, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from fintrack.core import KEYPOINT_COLORS, KEYPOINTS, SKELETON, Pose, Project, QCFlag, check_labels, image_name
from fintrack.ui.labeling_window import LabelingWindow

TILE_WIDTH = 240  # thumbnail width in pixels: full-size frames are scaled once and never kept
_SPACING = 8
_FLAG_COLOR = "#d9382c"
_CLEAN_COLOR = "#8a8a8a"
_LEGEND = "Click select · Arrows move · A approve · R reject · E/Enter relabel · Ctrl+S save"
_DECISION_TEXT = {None: "not reviewed", "approved": "approved", "rejected": "rejected", "relabel": "relabel"}


def _thumbnail(path, pose: Pose | None) -> QPixmap:
    """The label PNG scaled to TILE_WIDTH with the pose drawn on the scaled pixmap (pixel centres at (x + 0.5) * s)."""
    image = QImage(str(path))
    if image.isNull():
        pixmap = QPixmap(TILE_WIDTH, TILE_WIDTH * 3 // 4)
        pixmap.fill(QColor("#555555"))
        return pixmap
    scale = TILE_WIDTH / image.width()
    pixmap = QPixmap.fromImage(image.scaledToWidth(TILE_WIDTH, Qt.TransformationMode.SmoothTransformation))
    del image
    if pose is None:
        return pixmap
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    xy, visible = pose.xy, pose.visible
    index = {name: k for k, name in enumerate(KEYPOINTS)}

    def point(k):
        return (xy[k, 0] + 0.5) * scale, (xy[k, 1] + 0.5) * scale

    painter.setPen(QPen(QColor(255, 255, 255, 200), 1.5))
    for a, b in SKELETON:
        ka, kb = index[a], index[b]
        if visible[ka] and visible[kb]:
            (xa, ya), (xb, yb) = point(ka), point(kb)
            painter.drawLine(int(round(xa)), int(round(ya)), int(round(xb)), int(round(yb)))
    painter.setPen(Qt.PenStyle.NoPen)
    for name, k in index.items():
        if visible[k]:
            painter.setBrush(QColor(*KEYPOINT_COLORS[name]))
            x, y = point(k)
            painter.drawEllipse(int(round(x)) - 3, int(round(y)) - 3, 7, 7)
    painter.end()
    return pixmap


class _Tile(QFrame):
    def __init__(self, grid: "ReviewGrid", video_id: str, frame: int):
        super().__init__()
        self._grid = grid
        self.video_id = video_id
        self.frame = frame
        self.flags: list[QCFlag] = []
        self.decision: str | None = None
        self._current = False
        self.setObjectName("tile")
        self.setFixedWidth(TILE_WIDTH + 12)
        self.picture = QLabel(self)
        self.picture.setFixedSize(TILE_WIDTH, TILE_WIDTH * 3 // 4)
        self.caption = QLabel(f"{video_id} frame {frame}", self)
        self.flag_label = QLabel(self)
        self.flag_label.setWordWrap(True)
        self.flag_label.setStyleSheet(f"color: {_FLAG_COLOR};")
        self.decision_label = QLabel(self)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(2)
        for w in (self.picture, self.caption, self.flag_label, self.decision_label):
            layout.addWidget(w)
        self._restyle()

    def load(self, pose: Pose | None, flags: list[QCFlag]) -> None:
        """(Re)build the thumbnail and flag display from the saved label PNG."""
        self.flags = list(flags)
        pixmap = _thumbnail(self._grid.project.label_image_path(self.video_id, self.frame), pose)
        self.picture.setFixedSize(pixmap.size())
        self.picture.setPixmap(pixmap)
        text = "; ".join(f.message for f in self.flags)
        self.flag_label.setText(text)
        self.flag_label.setVisible(bool(text))
        self.setToolTip(text)
        self._restyle()

    def set_decision(self, decision: str | None) -> None:
        self.decision = decision
        self.decision_label.setText(_DECISION_TEXT[decision])

    def set_current(self, current: bool) -> None:
        self._current = current
        self._restyle()

    def _restyle(self) -> None:
        color = _FLAG_COLOR if self.flags else _CLEAN_COLOR
        width = 3 if self.flags else 1
        background = "palette(midlight)" if self._current else "palette(window)"
        self.setStyleSheet(f"#tile {{ border: {width}px solid {color}; background: {background}; }}")

    def mousePressEvent(self, event) -> None:
        self._grid.set_current(self._grid.tiles.index(self))
        event.accept()


class ReviewGrid(QWidget):
    """Top-level window over `project`'s labels. Decisions are edited in memory and written by Save or on close."""

    closed = Signal()  # the grid closed (after saving its decisions)

    def __init__(self, project: Project, parent=None):
        super().__init__(parent)
        self.setWindowFlag(Qt.WindowType.Window, True)
        self.setWindowTitle("Review labels")
        self.resize(900, 700)
        self.project = project
        self.tiles: list[_Tile] = []
        self.current = 0
        self.labeling_window: LabelingWindow | None = None
        self._saved = project.review_decisions()
        self._columns = 1
        self._close_failed = False

        self.approve_button = QPushButton("Approve", self)
        self.reject_button = QPushButton("Reject", self)
        self.relabel_button = QPushButton("Relabel", self)
        self.save_button = QPushButton("Save", self)
        self.status_label = QLabel("", self)
        self.status_label.setWordWrap(True)
        for b in (self.approve_button, self.reject_button, self.relabel_button, self.save_button):
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.approve_button.clicked.connect(lambda: self.decide("approved"))
        self.reject_button.clicked.connect(lambda: self.decide("rejected"))
        self.relabel_button.clicked.connect(self.reopen)
        self.save_button.clicked.connect(self.save)

        self._container = QWidget()
        self._grid_layout = QGridLayout(self._container)
        self._grid_layout.setSpacing(_SPACING)
        self._grid_layout.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self._scroll = QScrollArea(self)
        self._scroll.setWidgetResizable(True)
        self._scroll.setWidget(self._container)
        self._scroll.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._scroll.viewport().installEventFilter(self)  # columns follow the viewport width

        row = QHBoxLayout()
        for b in (self.approve_button, self.reject_button, self.relabel_button, self.save_button):
            row.addWidget(b)
        row.addStretch(1)
        layout = QVBoxLayout(self)
        layout.addLayout(row)
        layout.addWidget(self._scroll, 1)
        layout.addWidget(QLabel(_LEGEND, self))
        layout.addWidget(self.status_label)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        self._build()

    # -- tiles ---------------------------------------------------------------------------------------------------
    def _build(self) -> None:
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            for entry in self.project.videos():
                labels = self.project.labels(entry.video_id)
                if not labels:
                    continue
                flags = check_labels({image_name(f): p for f, p in labels.items()}, (entry.width, entry.height))
                for frame in sorted(labels):
                    tile = _Tile(self, entry.video_id, frame)
                    tile.load(labels[frame], flags[image_name(frame)])
                    tile.set_decision(self._saved.get((entry.video_id, frame)))
                    self.tiles.append(tile)
        finally:
            QApplication.restoreOverrideCursor()
        if self.tiles:
            self.tiles[0].set_current(True)
        self._reflow()

    def _reflow(self) -> None:
        width = self._scroll.viewport().width()
        cell = TILE_WIDTH + 12 + _SPACING
        self._columns = max(1, (width - _SPACING) // cell)
        for i, tile in enumerate(self.tiles):
            self._grid_layout.addWidget(tile, i // self._columns, i % self._columns)

    def _refresh_tile(self, tile: _Tile) -> None:
        """Re-read the tile's labels from disk (after the labeling window saved)."""
        entry = self.project.video(tile.video_id)
        pose = self.project.labels(tile.video_id).get(tile.frame)
        flags = []
        if pose is not None:
            flags = check_labels({image_name(tile.frame): pose}, (entry.width, entry.height))[image_name(tile.frame)]
        tile.load(pose, flags)

    # -- selection and decisions ---------------------------------------------------------------------------------
    def set_current(self, index: int) -> None:
        if not self.tiles:
            return
        index = max(0, min(index, len(self.tiles) - 1))
        self.tiles[self.current].set_current(False)
        self.current = index
        self.tiles[index].set_current(True)
        self._scroll.ensureWidgetVisible(self.tiles[index])

    def decide(self, decision: str) -> None:
        if self.tiles:
            self.tiles[self.current].set_decision(decision)
            self._close_failed = False

    def keyPressEvent(self, event: QKeyEvent) -> None:
        key, mods = event.key(), event.modifiers()
        step = {Qt.Key_Left: -1, Qt.Key_Right: 1, Qt.Key_Up: -self._columns, Qt.Key_Down: self._columns}.get(key)
        if step is not None:
            self.set_current(self.current + step)
        elif key == Qt.Key_S and mods & Qt.KeyboardModifier.ControlModifier:
            self.save()
        elif key == Qt.Key_A:
            self.decide("approved")
        elif key == Qt.Key_R:
            self.decide("rejected")
        elif key in (Qt.Key_E, Qt.Key_Return, Qt.Key_Enter):
            self.reopen()
        else:
            super().keyPressEvent(event)
            return
        event.accept()

    # -- reopen in the labeling window ---------------------------------------------------------------------------
    def reopen(self) -> None:
        if not self.tiles:
            return
        tile = self.tiles[self.current]
        key = (tile.video_id, tile.frame)
        open_window = self.labeling_window
        if open_window is not None and open_window.isVisible():
            # one labeling window at a time: the same frame raises it; another frame closes (and saves) it first
            if open_window.items != [key] and open_window.close():
                self._refresh_after_labeling(open_window)
            else:
                tile.set_decision("relabel")
                open_window.raise_()
                open_window.activateWindow()
                return
        try:
            window = LabelingWindow(self.project, [key])  # top-level; we keep the reference
        except Exception as exc:  # noqa: BLE001 - never let an exception escape a key press
            self.status_label.setText(f"Could not open the labeling window: {exc}")
            return
        self.labeling_window = window
        tile.set_decision("relabel")
        window.installEventFilter(self)
        window.show()

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:
        if obj is self._scroll.viewport() and event.type() == QEvent.Type.Resize:
            self._reflow()
        if isinstance(obj, LabelingWindow) and event.type() == QEvent.Type.Hide:
            QTimer.singleShot(0, lambda window=obj: self._refresh_after_labeling(window))
        return False

    def _refresh_after_labeling(self, window: LabelingWindow | None = None) -> None:
        window = window if window is not None else self.labeling_window
        if window is None or window.isVisible():
            return
        decisions = self.project.review_decisions()
        for video_id, frame in window.items:
            for tile in self.tiles:
                if (tile.video_id, tile.frame) == (video_id, frame):
                    self._refresh_tile(tile)
                    # saving the labels may have changed the stored decision (an edited approved frame becomes
                    # "relabel"): what is on disk is now the baseline, the tile keeps the decision shown
                    key = (video_id, frame)
                    if key in decisions:
                        self._saved[key] = decisions[key]
                    else:
                        self._saved.pop(key, None)

    # -- saving --------------------------------------------------------------------------------------------------
    def save(self) -> bool:
        """Writes every changed decision; False when one failed (message in status_label, it stays unsaved)."""
        ok, written = True, 0
        for tile in self.tiles:
            key = (tile.video_id, tile.frame)
            if tile.decision == self._saved.get(key):
                continue
            try:
                self.project.set_review_decision(tile.video_id, tile.frame, tile.decision)
            except Exception as exc:  # noqa: BLE001 - shown in the status line; the decision stays in memory
                self.status_label.setText(f"Could not save review decisions: {exc}")
                ok = False
                break
            if tile.decision is None:
                self._saved.pop(key, None)
            else:
                self._saved[key] = tile.decision
            written += 1
        if ok:
            self.status_label.setText(f"Saved {written} change(s)." if written else "Nothing to save.")
        return ok

    def closeEvent(self, event) -> None:
        if not self.save() and not self._close_failed:
            self._close_failed = True  # the message stays visible; closing again discards the unsaved decisions
            self.status_label.setText(self.status_label.text() + " Close again to discard them.")
            event.ignore()
            return
        super().closeEvent(event)
        self.closed.emit()
