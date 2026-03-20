import cv2


# draws the video layer
class OverlayRenderer:
    # set display limits
    def __init__(self, max_width: int = 960, max_height: int = 540) -> None:
        self.max_width = max_width
        self.max_height = max_height

    # fit the frame to the window
    def resize_for_display(
        self,
        frame,
        max_width: int | None = None,
        max_height: int | None = None,
        allow_upscale: bool = False,
    ):
        target_width = max_width if max_width and max_width > 0 else self.max_width
        target_height = max_height if max_height and max_height > 0 else self.max_height

        frame_height, frame_width = frame.shape[:2]
        scale = min(
            target_width / frame_width,
            target_height / frame_height,
        )
        if not allow_upscale:
            scale = min(scale, 1.0)

        display_width = max(1, int(frame_width * scale))
        display_height = max(1, int(frame_height * scale))
        display_size = (display_width, display_height)

        if scale == 1.0:
            return frame, display_size

        resized_frame = cv2.resize(
            frame,
            (display_width, display_height),
            interpolation=cv2.INTER_AREA,
        )
        return resized_frame, display_size

    # draw project and detector overlays
    def draw(
        self,
        frame,
        current_label,
        label_points,
        current_detections,
        track_point,
        track_point_estimated,
        confirmed_track_points,
        estimated_track_points,
        curve_points,
        debug_lines,
    ):
        output = frame.copy()

        if curve_points:
            for start_point, end_point in zip(curve_points, curve_points[1:]):
                cv2.line(
                    output,
                    start_point,
                    end_point,
                    (255, 140, 0),
                    1,
                    lineType=cv2.LINE_AA,
                )

        if confirmed_track_points:
            for start_point, end_point in zip(
                confirmed_track_points,
                confirmed_track_points[1:],
            ):
                cv2.line(output, start_point, end_point, (0, 200, 255), 2)

            for point in confirmed_track_points:
                cv2.circle(output, point, 4, (0, 220, 255), -1)

        if estimated_track_points:
            for start_point, end_point in zip(
                estimated_track_points,
                estimated_track_points[1:],
            ):
                cv2.line(output, start_point, end_point, (180, 255, 255), 1)

            for point in estimated_track_points:
                cv2.circle(output, point, 5, (180, 255, 255), 1)

        for detection in current_detections:
            left, top, right, bottom = detection.bbox
            cv2.rectangle(output, (left, top), (right, bottom), (255, 255, 0), 1)
            cv2.putText(
                output,
                f"{detection.confidence:.2f}",
                (left, max(18, top - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 0),
                1,
                lineType=cv2.LINE_AA,
            )

        if label_points:
            for start_point, end_point in zip(label_points, label_points[1:]):
                cv2.line(output, start_point, end_point, (0, 255, 120), 1)

            for point in label_points:
                cv2.circle(output, point, 4, (0, 255, 120), -1)

        if current_label is not None:
            cv2.circle(output, current_label, 7, (0, 255, 0), 2)
            cv2.circle(output, current_label, 2, (0, 255, 0), -1)

        if track_point is not None:
            track_color = (0, 255, 255)
            if track_point_estimated:
                track_color = (180, 255, 255)
            cv2.circle(output, track_point, 7, track_color, 2)

        if debug_lines:
            y_value = 24
            for line in debug_lines[:5]:
                cv2.putText(
                    output,
                    line,
                    (18, y_value),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 255),
                    2,
                    lineType=cv2.LINE_AA,
                )
                y_value += 22

        return output
