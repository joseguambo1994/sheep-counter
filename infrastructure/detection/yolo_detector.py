"""YOLOv8 detector adapter using Ultralytics."""

from __future__ import annotations

from typing import Any

from ultralytics import YOLO

from domain.entities.detection import Detection


class YOLODetector:
    """Runs YOLOv8 inference and maps outputs into domain entities."""

    def __init__(self, model_path: str = "yolov8n.pt") -> None:
        self._model = YOLO(model_path)

    def detect(self, frame: Any) -> tuple[list[Detection], Any]:
        """
        Run inference on one frame.

        Returns:
            tuple[list[Detection], Any]: Domain detections and an annotated image.
        """
        results = self._model(frame, verbose=False)
        if not results:
            raise RuntimeError("YOLO inference did not return any results.")

        result = results[0]
        names = result.names

        detections: list[Detection] = []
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

                detections.append(
                    Detection(
                        label=label,
                        confidence=float(confidence),
                        bounding_box=(
                            float(bbox[0]),
                            float(bbox[1]),
                            float(bbox[2]),
                            float(bbox[3]),
                        ),
                    )
                )

        annotated_frame = result.plot()
        return detections, annotated_frame
