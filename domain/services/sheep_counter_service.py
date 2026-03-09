"""Domain service containing sheep counting business rules."""

from __future__ import annotations

from domain.entities.detection import Detection


class SheepCounterService:
    """Filters detections to sheep above threshold and returns count."""

    def __init__(self, confidence_threshold: float = 0.25) -> None:
        self._confidence_threshold = confidence_threshold

    def filter_sheep_detections(self, detections: list[Detection]) -> list[Detection]:
        """Return detections labeled sheep with confidence above threshold."""
        return [
            detection
            for detection in detections
            if detection.label.lower() == "sheep"
            and detection.confidence >= self._confidence_threshold
        ]

    def count_sheep(self, detections: list[Detection]) -> int:
        """Return number of detections labeled as sheep with valid confidence."""
        return len(self.filter_sheep_detections(detections))
