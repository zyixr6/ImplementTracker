from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2


Point = tuple[int, int]
Rect = tuple[int, int, int, int]


@dataclass
class Detection:
    # one detector hit
    center: Point
    bbox: Rect
    confidence: float


# detector base type
class BaseDetector:
    # find objects in one frame
    def detect(self, frame) -> list[Detection]:
        raise NotImplementedError

    # name the backend
    @property
    def name(self) -> str:
        return self.__class__.__name__


# fallback when no model is loaded
class NullDetector(BaseDetector):
    # return no hits
    def detect(self, frame) -> list[Detection]:
        return []

    @property
    def name(self) -> str:
        return "no detector"


# ultralytics wrapper
class UltralyticsDetector(BaseDetector):
    # load one model file
    def __init__(self, model_path: str) -> None:
        from ultralytics import YOLO

        self.model_path = model_path
        self.model = YOLO(model_path)

    # run one inference step
    def detect(self, frame) -> list[Detection]:
        frame_height, frame_width = frame.shape[:2]
        image_size = max(960, min(1600, max(frame_width, frame_height)))
        results = self.model.predict(
            frame,
            verbose=False,
            conf=0.05,
            imgsz=image_size,
        )
        detections: list[Detection] = []
        if not results:
            return detections

        result = results[0]
        boxes = getattr(result, "boxes", None)
        if boxes is None:
            return detections

        for box in boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            confidence = float(box.conf[0].item())
            left = max(0, int(round(x1)))
            top = max(0, int(round(y1)))
            right = min(frame_width - 1, int(round(x2)))
            bottom = min(frame_height - 1, int(round(y2)))
            center_x = int(round((left + right) / 2))
            center_y = int(round((top + bottom) / 2))
            detections.append(
                Detection(
                    center=(center_x, center_y),
                    bbox=(left, top, right, bottom),
                    confidence=confidence,
                )
            )

        detections.sort(key=lambda detection: detection.confidence, reverse=True)
        return detections

    @property
    def name(self) -> str:
        return Path(self.model_path).name


# build a detector from one file
def build_detector(model_path: str) -> tuple[BaseDetector, str]:
    if not model_path:
        return NullDetector(), "no model selected."

    if not Path(model_path).exists():
        return NullDetector(), "model file was not found."

    try:
        detector = UltralyticsDetector(model_path)
    except ModuleNotFoundError:
        return (
            NullDetector(),
            "ultralytics is not installed. run 'pip install ultralytics' to use a model.",
        )
    except Exception as error:
        return NullDetector(), f"could not load model: {error}"

    return detector, f"loaded detector: {detector.name}"


# read one frame image for export
def write_frame_image(frame, image_path: Path) -> None:
    image_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(image_path), frame)
