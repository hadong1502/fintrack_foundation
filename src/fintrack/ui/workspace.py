"""Video workspace: the video list, the player and a side panel for later tickets (ticket #3)."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QHBoxLayout, QScrollArea, QVBoxLayout, QWidget

from fintrack.core import Project, VideoError, VideoSource, apply_recipe
from fintrack.ui.player import PlayerWidget
from fintrack.ui.recipe_panel import RecipePanel
from fintrack.ui.video_list import VideoListWidget


class VideoWorkspace(QWidget):
    """Owns the open `VideoSource` of the selected video and feeds it to the player."""

    sourceChanged = Signal()  # after a video selection has been handled and `current_source()` is up to date

    def __init__(self, project: Project, parent=None, *, library=None, device=None, demo: bool = False,
                 selection: bool = False, runner=None):
        super().__init__(parent)
        self.project = project
        self.selection_panel = None  # a FrameSelectionPanel when selection=True (ticket #9)
        self.demo_panel = None  # a DemoPanel when demo=True and a library is given (ticket #6)
        self.run_panel = None  # a RunPanel when the demo panel is built and a runner is given (ticket #12)
        self.finetune_panel = None  # a FineTunePanel when selection=True and a library and runner are given (#13)
        self.filter_panel = None  # a FilterPanel exactly when demo_panel is not None (ticket #7)
        self._source: VideoSource | None = None
        self.videos = VideoListWidget(project, self)
        self.player = PlayerWidget(self)
        self.side_panel = QVBoxLayout()
        self.side_panel.addWidget(self.videos)
        self.recipe_panel = RecipePanel(project, self)
        self.side_panel.addWidget(self.recipe_panel)
        if demo and library is not None:
            from fintrack.ui.demo_panel import DemoPanel
            from fintrack.ui.filter_panel import FilterPanel

            self.demo_panel = DemoPanel(self, library, device)
            self.filter_panel = FilterPanel(project, self)
            initial = project.annotation_settings()
            self.demo_panel.set_filters(initial.tail_chain, initial.filters)
            self.filter_panel.settingsChanged.connect(lambda s: self.demo_panel.set_filters(s.tail_chain, s.filters))
            self.sourceChanged.connect(self.demo_panel.clear)
            self.side_panel.addWidget(self.filter_panel)
            self.side_panel.addWidget(self.demo_panel)
            if runner is not None:
                from fintrack.ui.run_panel import RunPanel

                self.run_panel = RunPanel(self, library, runner, device)
                self.side_panel.addWidget(self.run_panel)

        if selection:
            from fintrack.ui.frame_selection_panel import FrameSelectionPanel

            self.selection_panel = FrameSelectionPanel(self, library, device)
            self.side_panel.addWidget(self.selection_panel)
            if library is not None and runner is not None:
                from fintrack.ui.finetune_panel import FineTunePanel

                self.finetune_panel = FineTunePanel(self, library, runner, device)
                self.side_panel.addWidget(self.finetune_panel)

        layout = QHBoxLayout(self)
        side = QWidget()
        side.setLayout(self.side_panel)
        scroll = QScrollArea(self)
        scroll.setWidget(side)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        self.side_scroll = scroll
        layout.addWidget(scroll)
        layout.addWidget(self.player, 1)

        self.videos.currentVideoChanged.connect(self._on_video_selected)
        self.recipe_panel.recipeChanged.connect(self._update_transform)
        self.recipe_panel.apply_ticked_button.clicked.connect(
            lambda: self.recipe_panel.apply_to(self.videos.ticked_ids())
        )
        self._on_video_selected(self.videos.current_id())

    def _known(self, video_id: str) -> bool:
        try:
            self.project.video(video_id)
        except KeyError:
            return False
        return True

    def current_source(self) -> VideoSource | None:
        return self._source

    def _close_source(self) -> None:
        source, self._source = self._source, None
        if source is not None:
            source.close()

    def _update_transform(self, *_args) -> None:
        """Point the player at the current recipe. The motion-view background is computed here, never inside the
        frame transform, so a missing video cannot raise out of a Qt slot."""
        video_id = self.videos.current_id()
        if video_id is None or not self._known(video_id):
            self.player.set_frame_transform(None)
            return
        recipe = self.recipe_panel.recipe()
        background = None
        if recipe.motion_view:
            try:
                background = self.project.background(video_id)
            except (VideoError, KeyError) as exc:
                self._warn(exc.args[0] if isinstance(exc, KeyError) and exc.args else str(exc))
                self.recipe_panel.motion_box.setChecked(False)  # re-enters here with motion view off
                return

        def transform(frame, _index):
            try:
                return apply_recipe(frame, recipe, background)
            except ValueError as exc:  # e.g. crop outside the frame: show the frame unadjusted
                self._warn(str(exc))
                return frame

        self.player.set_frame_transform(transform)

    def _warn(self, msg: str) -> None:
        self.videos.warning_label.setText(msg)
        self.videos.warning_label.setVisible(True)

    def _on_video_selected(self, video_id: str | None) -> None:
        self._open_selected(video_id)
        self.sourceChanged.emit()

    def _open_selected(self, video_id: str | None) -> None:
        self.player.set_video(None)
        self._close_source()
        self.recipe_panel.set_video(video_id if video_id is not None and self._known(video_id) else None)
        self._update_transform()
        if video_id is None:
            return
        source = None
        try:
            source = self.project.open_video(video_id)
            self.player.set_video(source)
        except (VideoError, KeyError) as exc:
            msg = exc.args[0] if isinstance(exc, KeyError) and exc.args else str(exc)
            if source is not None:
                source.close()
            self.player.set_video(None)
            self.player.view.show_message(msg)
            self._warn(msg)
            return
        self._source = source

    def shutdown(self) -> None:
        """Clear the player, close the open source and drop the demo panel's predictors (idempotent)."""
        if self.demo_panel is not None:
            self.demo_panel.release()
        if self.selection_panel is not None:
            self.selection_panel.release()
        self.player.set_video(None)
        self._close_source()

    def closeEvent(self, event) -> None:
        self.shutdown()
        super().closeEvent(event)
