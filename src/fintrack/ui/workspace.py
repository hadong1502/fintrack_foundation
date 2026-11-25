"""Video workspace: the video list, the player and a side panel for later tickets (ticket #3)."""

from __future__ import annotations

from PySide6.QtWidgets import QHBoxLayout, QVBoxLayout, QWidget

from fintrack.core import Project, VideoError, VideoSource
from fintrack.ui.player import PlayerWidget
from fintrack.ui.video_list import VideoListWidget


class VideoWorkspace(QWidget):
    """Owns the open `VideoSource` of the selected video and feeds it to the player."""

    def __init__(self, project: Project, parent=None):
        super().__init__(parent)
        self.project = project
        self._source: VideoSource | None = None
        self.videos = VideoListWidget(project, self)
        self.player = PlayerWidget(self)
        self.side_panel = QVBoxLayout()
        self.side_panel.addWidget(self.videos)

        layout = QHBoxLayout(self)
        layout.addLayout(self.side_panel)
        layout.addWidget(self.player, 1)

        self.videos.currentVideoChanged.connect(self._on_video_selected)
        self._on_video_selected(self.videos.current_id())

    def current_source(self) -> VideoSource | None:
        return self._source

    def _close_source(self) -> None:
        source, self._source = self._source, None
        if source is not None:
            source.close()

    def _on_video_selected(self, video_id: str | None) -> None:
        self.player.set_video(None)
        self._close_source()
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
            self.videos.warning_label.setText(msg)
            self.videos.warning_label.setVisible(True)
            return
        self._source = source

    def shutdown(self) -> None:
        """Clear the player and close the open source (idempotent)."""
        self.player.set_video(None)
        self._close_source()

    def closeEvent(self, event) -> None:
        self.shutdown()
        super().closeEvent(event)
