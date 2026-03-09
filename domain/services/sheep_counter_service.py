"""Domain service containing sheep counting business rules."""

from __future__ import annotations

from domain.entities.detection import Detection


class SheepCounterService:
    """Filters detections to sheep above threshold and returns count."""

    def __init__(self, confidence_threshold: float = 0.25) -> None:
        self._confidence_threshold = confidence_threshold

    def count_sheep(self, detections: list[Detection]) -> int:
        """Return number of detections labeled as sheep with valid confidence."""
        sheep_detections = [
            detection
            for detection in detections
            if detection.label.lower() == "sheep"
            and detection.confidence >= self._confidence_threshold
        ]
        return len(sheep_detections)
