"""Domain entity representing one object detection result."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Detection:
    """Represents a detected object in an image."""

    label: str
    confidence: float
    bounding_box: tuple[float, float, float, float]
