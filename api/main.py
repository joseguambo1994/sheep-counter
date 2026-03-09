"""CLI entry point for counting sheep from a short RTSP stream window."""

from __future__ import annotations

import argparse
import sys
from typing import Literal

import cv2

from application.use_cases.count_sheep_stream import CountSheepStreamUseCase
from domain.services.line_crossing_counter_service import LineCrossingCounterService
from domain.services.sheep_counter_service import SheepCounterService
from infrastructure.camera.rtsp_camera import RTSPCamera
from infrastructure.detection.yolo_detector import YOLODetector


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Analyze a short RTSP stream, count sheep, and save annotated video."
    )
    parser.add_argument(
        "--rtsp-url",
        required=True,
        help="RTSP stream URL (example: rtsp://USER:PASS@IP:554/stream1).",
    )
    parser.add_argument(
        "--output",
        default="output.mp4",
        help="Path to save the annotated video (default: output.mp4).",
    )
    parser.add_argument(
        "--duration-seconds",
        type=float,
        default=3.0,
        help="How long to analyze the stream in seconds (default: 3.0).",
    )
    parser.add_argument(
        "--line-position-ratio",
        type=float,
        default=0.5,
        help="Line position ratio on active axis (x for left/right, y for top/bottom).",
    )
    parser.add_argument(
        "--direction",
        choices=[
            "left-to-right",
            "right-to-left",
            "both",
            "top-to-bottom",
            "bottom-to-top",
        ],
        default="left-to-right",
        help="Count crossing direction (default: left-to-right).",
    )
    return parser.parse_args()


def main() -> int:
    """Build dependencies, analyze stream, print result, and save video."""
    args = parse_args()

    camera = RTSPCamera(args.rtsp_url)
    detector = YOLODetector(model_path="yolov8n.pt")
    sheep_counter = SheepCounterService(confidence_threshold=0.25)
    line_crossing_counter = LineCrossingCounterService(
        line_position_ratio=args.line_position_ratio,
        direction=cast_direction(args.direction),
    )
    use_case = CountSheepStreamUseCase(
        camera=camera,
        detector=detector,
        sheep_counter=sheep_counter,
        line_crossing_counter=line_crossing_counter,
    )

    try:
        result = use_case.execute(duration_seconds=args.duration_seconds)
    except Exception as exc:  # noqa: BLE001
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if not result.frames:
        print("Error: no frames were processed.", file=sys.stderr)
        return 1

    first_frame = result.frames[0].annotated_frame
    frame_height, frame_width = first_frame.shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(args.output, fourcc, result.fps, (frame_width, frame_height))
    if not writer.isOpened():
        print(f"Error: failed to create output video at {args.output}", file=sys.stderr)
        return 1

    total_frames = len(result.frames)
    for index, frame_result in enumerate(result.frames, start=1):
        frame_to_write = frame_result.annotated_frame.copy()
        if result.line_axis == "x":
            cv2.line(
                frame_to_write,
                (result.line_coordinate, 0),
                (result.line_coordinate, frame_height),
                (0, 255, 255),
                2,
            )
        else:
            cv2.line(
                frame_to_write,
                (0, result.line_coordinate),
                (frame_width, result.line_coordinate),
                (0, 255, 255),
                2,
            )
        cv2.putText(
            frame_to_write,
            f"Current sheep: {frame_result.sheep_count}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame_to_write,
            f"Cumulative crossings: {frame_result.cumulative_crossings}",
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame_to_write,
            f"Frame: {index}/{total_frames}",
            (20, 115),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        writer.write(frame_to_write)

    writer.release()

    print(f"Max sheep detected in {args.duration_seconds:.1f}s: {result.max_sheep_count}")
    print(f"Cumulative crossings ({args.direction}): {result.total_crossings}")
    print(f"Processed frames: {total_frames}")
    print(f"Annotated video saved to: {args.output}")
    return 0


def cast_direction(
    value: str,
) -> Literal["left-to-right", "right-to-left", "both", "top-to-bottom", "bottom-to-top"]:
    """Narrow argparse string value to supported direction literal."""
    return value  # argparse choices enforce the valid values


if __name__ == "__main__":
    raise SystemExit(main())
