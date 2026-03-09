"""RTSP camera adapter using OpenCV."""

from __future__ import annotations

from typing import Any

import cv2


class RTSPCamera:
    """Captures a single frame from an RTSP stream."""

    def __init__(self, rtsp_url: str) -> None:
        self._rtsp_url = rtsp_url

    def capture_frame(self) -> Any:
        """
        Connect to RTSP stream and capture one frame.

        Raises:
            RuntimeError: If stream cannot be opened or frame cannot be read.
        """
        cap = cv2.VideoCapture(self._rtsp_url)
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"Could not open RTSP stream: {self._rtsp_url}")

        success, frame = cap.read()
        cap.release()

        if not success or frame is None:
            raise RuntimeError("Could not read frame from RTSP stream.")

        return frame
