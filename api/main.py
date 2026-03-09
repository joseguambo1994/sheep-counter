"""CLI entry point for realtime sheep counting from an RTSP stream."""

from __future__ import annotations

import argparse
import sys
import time
from typing import Literal

import cv2

from domain.services.line_crossing_counter_service import LineCrossingCounterService
from domain.services.sheep_counter_service import SheepCounterService
from infrastructure.camera.rtsp_camera import RTSPCamera
from infrastructure.detection.yolo_detector import YOLODetector


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Run realtime sheep counting on RTSP and save annotated video."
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
        help="How long to analyze the stream in seconds (default: 3.0, ignored with --continuous).",
    )
    parser.add_argument(
        "--continuous",
        action="store_true",
        help="Run continuously until you press q in preview window.",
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
    parser.add_argument(
        "--show-preview",
        action="store_true",
        help="Show realtime preview window while processing (press q to stop).",
    )
    return parser.parse_args()


def main() -> int:
    """Build dependencies, process stream in realtime, and save video."""
    args = parse_args()
    preview_enabled = args.show_preview or args.continuous

    camera = RTSPCamera(args.rtsp_url)
    detector = YOLODetector(model_path="yolov8n.pt")
    sheep_counter = SheepCounterService(confidence_threshold=0.25)
    line_crossing_counter = LineCrossingCounterService(
        line_position_ratio=args.line_position_ratio,
        direction=cast_direction(args.direction),
    )
    writer = None
    processed_frames = 0
    max_sheep_count = 0

    try:
        cap, fps = camera.open_capture()
        start_time = time.monotonic()

        while args.continuous or (time.monotonic() - start_time) < args.duration_seconds:
            success, frame = cap.read()
            if not success or frame is None:
                break

            detections, annotated_frame = detector.detect(frame)
            sheep_detections = sheep_counter.filter_sheep_detections(detections)
            sheep_count = len(sheep_detections)
            max_sheep_count = max(max_sheep_count, sheep_count)

            frame_height, frame_width = annotated_frame.shape[:2]
            cumulative_crossings = line_crossing_counter.update(
                sheep_detections=sheep_detections,
                frame_width=frame_width,
                frame_height=frame_height,
            )

            if writer is None:
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(args.output, fourcc, fps, (frame_width, frame_height))
                if not writer.isOpened():
                    raise RuntimeError(f"Failed to create output video at {args.output}")

            frame_to_write = annotated_frame.copy()
            if line_crossing_counter.line_axis == "x":
                cv2.line(
                    frame_to_write,
                    (line_crossing_counter.line_coordinate, 0),
                    (line_crossing_counter.line_coordinate, frame_height),
                    (0, 255, 255),
                    2,
                )
            else:
                cv2.line(
                    frame_to_write,
                    (0, line_crossing_counter.line_coordinate),
                    (frame_width, line_crossing_counter.line_coordinate),
                    (0, 255, 255),
                    2,
                )

            overlay_frame_number = processed_frames + 1
            current_text = f"OVEJAS EN FRAME: {sheep_count}"
            crossings_text = f"TOTAL DE OVEJAS: {cumulative_crossings}"
            current_scale = 2.4
            crossings_scale = 3.2
            current_thickness = 5
            crossings_thickness = 7

            cv2.putText(
                frame_to_write,
                current_text,
                (20, 90),
                cv2.FONT_HERSHEY_COMPLEX,
                current_scale,
                (0, 255, 0),
                current_thickness,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame_to_write,
                crossings_text,
                (20, 180),
                cv2.FONT_HERSHEY_TRIPLEX,
                crossings_scale,
                (0, 0, 255),
                crossings_thickness,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame_to_write,
                f"Frame: {overlay_frame_number}",
                (20, 235),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

            writer.write(frame_to_write)
            processed_frames += 1

            if preview_enabled:
                cv2.imshow("sheep-counter-realtime", frame_to_write)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    except Exception as exc:  # noqa: BLE001
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    finally:
        if "cap" in locals():
            cap.release()
        if writer is not None:
            writer.release()
        if preview_enabled:
            cv2.destroyAllWindows()

    if processed_frames == 0:
        print("Error: no frames were processed.", file=sys.stderr)
        return 1

    if args.continuous:
        print(f"Max sheep detected (continuous): {max_sheep_count}")
    else:
        print(f"Max sheep detected in {args.duration_seconds:.1f}s: {max_sheep_count}")
    print(f"Cumulative crossings ({args.direction}): {line_crossing_counter.total_crossings}")
    print(f"Processed frames: {processed_frames}")
    print(f"Annotated video saved to: {args.output}")
    return 0


def cast_direction(
    value: str,
) -> Literal["left-to-right", "right-to-left", "both", "top-to-bottom", "bottom-to-top"]:
    """Narrow argparse string value to supported direction literal."""
    return value  # argparse choices enforce the valid values


if __name__ == "__main__":
    raise SystemExit(main())
