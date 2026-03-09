"""Use case for counting sheep from a single camera frame."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from domain.entities.detection import Detection
from domain.services.sheep_counter_service import SheepCounterService


class CameraPort(Protocol):
    """Application-facing camera contract."""

    def capture_frame(self) -> Any:
        """Capture and return one frame."""


class DetectorPort(Protocol):
    """Application-facing detection contract."""

    def detect(self, frame: Any) -> tuple[list[Detection], Any]:
        """
        Run object detection.

        Returns:
            tuple[list[Detection], Any]: Detections and an annotated frame.
        """


@dataclass(frozen=True)
class CountSheepResult:
    """Result returned by the count sheep use case."""

    sheep_count: int
    annotated_frame: Any


class CountSheepUseCase:
    """Orchestrates camera capture, detection, and sheep counting."""

    def __init__(
        self,
        camera: CameraPort,
        detector: DetectorPort,
        sheep_counter: SheepCounterService,
    ) -> None:
        self._camera = camera
        self._detector = detector
        self._sheep_counter = sheep_counter

    def execute(self) -> CountSheepResult:
        """Capture one frame, detect objects, and count sheep."""
        frame = self._camera.capture_frame()
        detections, annotated_frame = self._detector.detect(frame)
        sheep_count = self._sheep_counter.count_sheep(detections)
        return CountSheepResult(
            sheep_count=sheep_count,
            annotated_frame=annotated_frame,
        )
