"""Use case for counting sheep in a short video stream window."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from domain.entities.detection import Detection
from domain.services.line_crossing_counter_service import LineCrossingCounterService
from domain.services.sheep_counter_service import SheepCounterService


class StreamCameraPort(Protocol):
    """Application-facing stream camera contract."""

    def capture_frames(self, duration_seconds: float) -> tuple[list[Any], float]:
        """Capture frames from stream and return (frames, fps)."""


class DetectorPort(Protocol):
    """Application-facing detection contract."""

    def detect(self, frame: Any) -> tuple[list[Detection], Any]:
        """Run object detection and return detections + annotated frame."""


@dataclass(frozen=True)
class StreamFrameResult:
    """One processed frame with its sheep count."""

    sheep_count: int
    cumulative_crossings: int
    annotated_frame: Any


@dataclass(frozen=True)
class CountSheepStreamResult:
    """Aggregated result for a fixed stream analysis window."""

    frames: list[StreamFrameResult]
    fps: float
    max_sheep_count: int
    total_crossings: int
    line_axis: str
    line_coordinate: int


class CountSheepStreamUseCase:
    """Processes a stream window and counts sheep on each frame."""

    def __init__(
        self,
        camera: StreamCameraPort,
        detector: DetectorPort,
        sheep_counter: SheepCounterService,
        line_crossing_counter: LineCrossingCounterService,
    ) -> None:
        self._camera = camera
        self._detector = detector
        self._sheep_counter = sheep_counter
        self._line_crossing_counter = line_crossing_counter

    def execute(self, duration_seconds: float) -> CountSheepStreamResult:
        """Capture frames for a duration and compute sheep counts."""
        frames, fps = self._camera.capture_frames(duration_seconds=duration_seconds)

        processed_frames: list[StreamFrameResult] = []
        max_sheep_count = 0

        for frame in frames:
            detections, annotated_frame = self._detector.detect(frame)
            sheep_detections = self._sheep_counter.filter_sheep_detections(detections)
            sheep_count = len(sheep_detections)
            frame_height = int(annotated_frame.shape[0])
            frame_width = int(annotated_frame.shape[1])
            cumulative_crossings = self._line_crossing_counter.update(
                sheep_detections=sheep_detections,
                frame_width=frame_width,
                frame_height=frame_height,
            )
            max_sheep_count = max(max_sheep_count, sheep_count)
            processed_frames.append(
                StreamFrameResult(
                    sheep_count=sheep_count,
                    cumulative_crossings=cumulative_crossings,
                    annotated_frame=annotated_frame,
                )
            )

        return CountSheepStreamResult(
            frames=processed_frames,
            fps=fps,
            max_sheep_count=max_sheep_count,
            total_crossings=self._line_crossing_counter.total_crossings,
            line_axis=self._line_crossing_counter.line_axis,
            line_coordinate=self._line_crossing_counter.line_coordinate,
        )
