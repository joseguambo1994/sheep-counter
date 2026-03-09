"""CLI entry point for counting sheep from one RTSP frame."""

from __future__ import annotations

import argparse
import sys

import cv2

from application.use_cases.count_sheep import CountSheepUseCase
from domain.services.sheep_counter_service import SheepCounterService
from infrastructure.camera.rtsp_camera import RTSPCamera
from infrastructure.detection.yolo_detector import YOLODetector


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Capture one RTSP frame, detect sheep, and return a count."
    )
    parser.add_argument(
        "--rtsp-url",
        required=True,
        help="RTSP stream URL (example: rtsp://USER:PASS@IP:554/stream1).",
    )
    parser.add_argument(
        "--output",
        default="output.jpg",
        help="Path to save the annotated image (default: output.jpg).",
    )
    return parser.parse_args()


def main() -> int:
    """Build dependencies, run use case once, print result, and save image."""
    args = parse_args()

    camera = RTSPCamera(args.rtsp_url)
    detector = YOLODetector(model_path="yolov8n.pt")
    sheep_counter = SheepCounterService(confidence_threshold=0.25)
    use_case = CountSheepUseCase(
        camera=camera,
        detector=detector,
        sheep_counter=sheep_counter,
    )

    try:
        result = use_case.execute()
    except Exception as exc:  # noqa: BLE001
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if not cv2.imwrite(args.output, result.annotated_frame):
        print(f"Error: failed to save image to {args.output}", file=sys.stderr)
        return 1

    print(f"Sheep detected: {result.sheep_count}")
    print(f"Annotated image saved to: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
