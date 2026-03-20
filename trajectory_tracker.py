from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from detector_pipeline import Detection


Point = tuple[int, int]


@dataclass
class TrackPoint:
    # one point on the reviewed track
    frame_index: int
    point: Point
    score: float
    estimated: bool


# detector-first review track
class DetectionReviewTrack:
    MAX_PREDICTION_GAP = 6
    DETECTION_GATE = 120.0
    CONFIRMED_SCORE = 0.12

    # set defaults
    def __init__(self) -> None:
        self.track_points: dict[int, TrackPoint] = {}
        self.fit_points: list[TrackPoint] = []
        self.x_coeffs: np.ndarray | None = None
        self.y_coeffs: np.ndarray | None = None

    # clear the track
    def clear(self) -> None:
        self.track_points.clear()
        self.fit_points = []
        self.x_coeffs = None
        self.y_coeffs = None

    # rebuild from detector outputs
    def build(
        self,
        detections_by_frame: dict[int, list[Detection]],
        total_frames: int,
    ) -> None:
        self.clear()

        last_point: Point | None = None
        last_confirmed_point: Point | None = None
        last_confirmed_frame: int | None = None
        velocity = (0.0, 0.0)
        misses = 0

        for frame_index in range(1, total_frames + 1):
            predicted_point = self._predict_point(frame_index, last_point, velocity)
            detections = detections_by_frame.get(frame_index, [])
            chosen_detection, chosen_score = self._choose_detection(
                detections,
                predicted_point,
            )

            if chosen_detection is not None and chosen_score >= self.CONFIRMED_SCORE:
                current_point = chosen_detection.center
                current_track_point = TrackPoint(
                    frame_index=frame_index,
                    point=current_point,
                    score=chosen_detection.confidence,
                    estimated=False,
                )
                self.track_points[frame_index] = current_track_point
                self.fit_points.append(current_track_point)

                if last_confirmed_point is not None and last_confirmed_frame is not None:
                    frame_gap = max(1, frame_index - last_confirmed_frame)
                    velocity = (
                        (current_point[0] - last_confirmed_point[0]) / frame_gap,
                        (current_point[1] - last_confirmed_point[1]) / frame_gap,
                    )

                last_point = current_point
                last_confirmed_point = current_point
                last_confirmed_frame = frame_index
                misses = 0
                self._refit()
                continue

            if predicted_point is None or misses >= self.MAX_PREDICTION_GAP:
                continue

            estimated_track_point = TrackPoint(
                frame_index=frame_index,
                point=predicted_point,
                score=0.0,
                estimated=True,
            )
            self.track_points[frame_index] = estimated_track_point
            last_point = predicted_point
            misses += 1

    # list all visible points
    def visible_points(self, current_frame: int) -> list[Point]:
        return [
            track_point.point
            for frame_index, track_point in sorted(self.track_points.items())
            if frame_index <= current_frame
        ]

    # list only confirmed points
    def confirmed_points(self, current_frame: int) -> list[Point]:
        return [
            track_point.point
            for frame_index, track_point in sorted(self.track_points.items())
            if frame_index <= current_frame and not track_point.estimated
        ]

    # list only estimated points
    def estimated_points(self, current_frame: int) -> list[Point]:
        return [
            track_point.point
            for frame_index, track_point in sorted(self.track_points.items())
            if frame_index <= current_frame and track_point.estimated
        ]

    # read one frame point
    def point_for_frame(self, frame_index: int) -> Point | None:
        track_point = self.track_points.get(frame_index)
        if track_point is None:
            return None
        return track_point.point

    # check if one frame was estimated
    def is_estimated_frame(self, frame_index: int) -> bool:
        track_point = self.track_points.get(frame_index)
        if track_point is None:
            return False
        return track_point.estimated

    # draw the fitted path
    def curve_points(self, current_frame: int) -> list[Point]:
        if len(self.fit_points) < 3 or self.x_coeffs is None or self.y_coeffs is None:
            return []

        start_frame = self.fit_points[0].frame_index
        sample_count = min(120, max(12, current_frame - start_frame + 1))
        sampled_frames = np.linspace(start_frame, current_frame, sample_count)
        points: list[Point] = []
        for frame_value in sampled_frames:
            x_value = float(np.polyval(self.x_coeffs, frame_value))
            y_value = float(np.polyval(self.y_coeffs, frame_value))
            points.append((int(round(x_value)), int(round(y_value))))
        return points

    # choose one detector hit
    def _choose_detection(
        self,
        detections: list[Detection],
        predicted_point: Point | None,
    ) -> tuple[Detection | None, float]:
        if not detections:
            return None, 0.0

        best_detection = None
        best_score = -1.0
        for detection in detections:
            score = detection.confidence
            if predicted_point is not None:
                distance = self._distance(predicted_point, detection.center)
                distance_score = max(0.0, 1.0 - (distance / self.DETECTION_GATE))
                score = (score * 0.7) + (distance_score * 0.3)

            if score > best_score:
                best_score = score
                best_detection = detection

        return best_detection, best_score

    # predict one next point
    def _predict_point(
        self,
        frame_index: int,
        last_point: Point | None,
        velocity: tuple[float, float],
    ) -> Point | None:
        if self.x_coeffs is not None and self.y_coeffs is not None and len(self.fit_points) >= 3:
            x_value = float(np.polyval(self.x_coeffs, frame_index))
            y_value = float(np.polyval(self.y_coeffs, frame_index))
            return int(round(x_value)), int(round(y_value))

        if last_point is None:
            return None

        return (
            int(round(last_point[0] + velocity[0])),
            int(round(last_point[1] + velocity[1])),
        )

    # refit the smoothing curve
    def _refit(self) -> None:
        if len(self.fit_points) < 2:
            self.x_coeffs = None
            self.y_coeffs = None
            return

        recent_points = self.fit_points[-40:]
        frames = np.array([point.frame_index for point in recent_points], dtype=np.float64)
        xs = np.array([point.point[0] for point in recent_points], dtype=np.float64)
        ys = np.array([point.point[1] for point in recent_points], dtype=np.float64)
        weights = np.array(
            [max(0.2, point.score) for point in recent_points],
            dtype=np.float64,
        )

        self.x_coeffs = np.polyfit(frames, xs, 1, w=weights)
        y_degree = min(2, len(recent_points) - 1)
        self.y_coeffs = np.polyfit(frames, ys, y_degree, w=weights)

    # measure one distance
    def _distance(self, first_point: Point, second_point: Point) -> float:
        return math.hypot(
            second_point[0] - first_point[0],
            second_point[1] - first_point[1],
        )
