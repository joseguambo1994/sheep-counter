"""Domain service for counting sheep crossing a virtual line."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

from domain.entities.detection import Detection


@dataclass
class _TrackState:
    """Internal state for one tracked sheep."""

    centroid: tuple[float, float]
    side: str
    missed_frames: int = 0
    has_crossed: bool = False


class LineCrossingCounterService:
    """Tracks sheep and counts line-crossing events cumulatively."""

    def __init__(
        self,
        line_position_ratio: float = 0.5,
        direction: str = "left-to-right",
        max_distance_px: float = 120.0,
        max_missed_frames: int = 6,
    ) -> None:
        if not 0.05 <= line_position_ratio <= 0.95:
            raise ValueError("line_position_ratio must be between 0.05 and 0.95.")
        if direction not in {
            "left-to-right",
            "right-to-left",
            "both",
            "top-to-bottom",
            "bottom-to-top",
        }:
            raise ValueError(
                "direction must be one of: left-to-right, right-to-left, both, top-to-bottom, bottom-to-top."
            )

        self._line_position_ratio = line_position_ratio
        self._direction = direction
        self._max_distance_px = max_distance_px
        self._max_missed_frames = max_missed_frames
        self._line_axis: Literal["x", "y"] = (
            "x" if direction in {"left-to-right", "right-to-left", "both"} else "y"
        )

        self._line_coordinate: int | None = None
        self._tracks: dict[int, _TrackState] = {}
        self._next_track_id = 1
        self._total_crossings = 0

    @property
    def line_axis(self) -> Literal["x", "y"]:
        """Return the axis used for line-crossing checks."""
        return self._line_axis

    @property
    def line_coordinate(self) -> int:
        """Return line coordinate in pixels once initialized."""
        if self._line_coordinate is None:
            return 0
        return self._line_coordinate

    @property
    def total_crossings(self) -> int:
        """Return cumulative crossing count."""
        return self._total_crossings

    def update(self, sheep_detections: list[Detection], frame_width: int, frame_height: int) -> int:
        """Update tracker with frame detections and return cumulative crossings."""
        if self._line_coordinate is None:
            if self._line_axis == "x":
                self._line_coordinate = int(frame_width * self._line_position_ratio)
            else:
                self._line_coordinate = int(frame_height * self._line_position_ratio)

        centroids = [self._centroid(det) for det in sheep_detections]
        unmatched_indices = set(range(len(centroids)))

        for track_id in list(self._tracks.keys()):
            track = self._tracks[track_id]
            best_idx, best_dist = self._find_best_match(track.centroid, centroids, unmatched_indices)

            if best_idx is None or best_dist > self._max_distance_px:
                track.missed_frames += 1
                continue

            unmatched_indices.remove(best_idx)
            new_centroid = centroids[best_idx]
            previous_side = track.side
            current_side = self._region(new_centroid)

            if (
                not track.has_crossed
                and previous_side != current_side
                and self._is_valid_direction(previous_side, current_side)
            ):
                self._total_crossings += 1
                track.has_crossed = True

            track.centroid = new_centroid
            track.side = current_side
            track.missed_frames = 0

        for detection_index in unmatched_indices:
            centroid = centroids[detection_index]
            self._tracks[self._next_track_id] = _TrackState(
                centroid=centroid,
                side=self._region(centroid),
            )
            self._next_track_id += 1

        self._tracks = {
            track_id: track
            for track_id, track in self._tracks.items()
            if track.missed_frames <= self._max_missed_frames
        }

        return self._total_crossings

    def _find_best_match(
        self,
        reference: tuple[float, float],
        centroids: list[tuple[float, float]],
        unmatched_indices: set[int],
    ) -> tuple[int | None, float]:
        """Return nearest centroid index and distance for a tracked sheep."""
        best_idx: int | None = None
        best_dist = float("inf")
        for index in unmatched_indices:
            dist = math.dist(reference, centroids[index])
            if dist < best_dist:
                best_dist = dist
                best_idx = index
        return best_idx, best_dist

    def _is_valid_direction(self, previous_side: str, current_side: str) -> bool:
        """Check whether side transition should increment cumulative counter."""
        if self._direction == "both":
            return previous_side != current_side
        if self._direction == "left-to-right":
            return previous_side == "left" and current_side == "right"
        if self._direction == "right-to-left":
            return previous_side == "right" and current_side == "left"
        if self._direction == "top-to-bottom":
            return previous_side == "top" and current_side == "bottom"
        return previous_side == "bottom" and current_side == "top"

    @staticmethod
    def _centroid(detection: Detection) -> tuple[float, float]:
        """Return bbox center point for matching and side checks."""
        x1, y1, x2, y2 = detection.bounding_box
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

    def _region(self, centroid: tuple[float, float]) -> str:
        """Map centroid to region split by configured counting line."""
        if self._line_coordinate is None:
            raise RuntimeError("line coordinate not initialized.")

        x_position, y_position = centroid
        if self._line_axis == "x":
            return "left" if x_position < self._line_coordinate else "right"
        return "top" if y_position < self._line_coordinate else "bottom"
