"""YOLOv8 detector adapter using Ultralytics."""

from __future__ import annotations

from typing import Any

import cv2
from ultralytics import YOLO

from domain.entities.detection import Detection


class YOLODetector:
    """Runs YOLOv8 inference and maps outputs into domain entities."""

    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        confidence_threshold: float = 0.25,
        target_label: str = "sheep",
    ) -> None:
        self._model = YOLO(model_path)
        self._confidence_threshold = confidence_threshold
        self._target_label = target_label.lower()

    def detect(self, frame: Any) -> tuple[list[Detection], Any]:
        """
        Run inference on one frame.

        Returns:
            tuple[list[Detection], Any]: Domain detections and an annotated image.
        """
        results = self._model(frame, verbose=False, conf=self._confidence_threshold)
        if not results:
            raise RuntimeError("YOLO inference did not return any results.")

        result = results[0]
        names = result.names

        detections: list[Detection] = []
        annotated_frame = frame.copy()
        boxes = result.boxes
        if boxes is not None:
            class_ids = boxes.cls.tolist()
            confidences = boxes.conf.tolist()
            coordinates = boxes.xyxy.tolist()

            for class_id, confidence, bbox in zip(class_ids, confidences, coordinates):
                class_index = int(class_id)
                if isinstance(names, dict):
                    label = str(names.get(class_index, class_index))
                else:
                    label = str(names[class_index])

                if label.lower() != self._target_label:
                    continue

                detection = Detection(
                    label=label,
                    confidence=float(confidence),
                    bounding_box=(
                        float(bbox[0]),
                        float(bbox[1]),
                        float(bbox[2]),
                        float(bbox[3]),
                    ),
                )
                detections.append(detection)
                self._draw_sheep_box(annotated_frame, detection)

        return detections, annotated_frame

    @staticmethod
    def _draw_sheep_box(frame: Any, detection: Detection) -> None:
        """Draw only sheep detections on frame."""
        x1, y1, x2, y2 = detection.bounding_box
        pt1 = (int(x1), int(y1))
        pt2 = (int(x2), int(y2))
        cv2.rectangle(frame, pt1, pt2, (0, 200, 0), 2)
        cv2.putText(
            frame,
            f"sheep {detection.confidence:.2f}",
            (pt1[0], max(18, pt1[1] - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 220, 0),
            2,
            cv2.LINE_AA,
        )
