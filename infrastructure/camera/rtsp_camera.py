"""RTSP camera adapter using OpenCV."""

from __future__ import annotations

import math
import time
from typing import Any

import cv2


class RTSPCamera:
    """Captures a single frame from an RTSP stream."""

    def __init__(self, rtsp_url: str) -> None:
        self._rtsp_url = rtsp_url

    def open_capture(self) -> tuple[Any, float]:
        """
        Open RTSP capture and return handle plus resolved FPS.

        Raises:
            RuntimeError: If stream cannot be opened.
        """
        cap = cv2.VideoCapture(self._rtsp_url)
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"Could not open RTSP stream: {self._rtsp_url}")

        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if not math.isfinite(fps) or fps <= 1.0:
            fps = 20.0

        return cap, fps

    def capture_frame(self) -> Any:
        """
        Connect to RTSP stream and capture one frame.

        Raises:
            RuntimeError: If stream cannot be opened or frame cannot be read.
        """
        cap, _ = self.open_capture()

        success, frame = cap.read()
        cap.release()

        if not success or frame is None:
            raise RuntimeError("Could not read frame from RTSP stream.")

        return frame

    def capture_frames(self, duration_seconds: float) -> tuple[list[Any], float]:
        """
        Capture frames from an RTSP stream for a fixed duration.

        Returns:
            tuple[list[Any], float]: Captured frames and stream FPS (fallback to 20.0).

        Raises:
            RuntimeError: If stream cannot be opened or no frames were captured.
        """
        if duration_seconds <= 0:
            raise RuntimeError("duration_seconds must be greater than 0.")

        cap, fps = self.open_capture()

        start_time = time.monotonic()
        frames: list[Any] = []

        while (time.monotonic() - start_time) < duration_seconds:
            success, frame = cap.read()
            if not success or frame is None:
                break
            frames.append(frame)

        cap.release()

        if not frames:
            raise RuntimeError("Could not read frames from RTSP stream.")

        return frames, fps
