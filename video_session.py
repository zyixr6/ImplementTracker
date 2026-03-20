from pathlib import Path

import cv2


# video reader
class VideoSession:
    # set defaults
    def __init__(self) -> None:
        self.capture = None
        self.file_path = ""
        self.current_frame = None
        self.current_frame_index = 0
        self.total_frames = 0
        self.fps = 30.0
        self.frame_delay_ms = 33
        self.video_size = (0, 0)
        self.ended = False

    # check if a file is open
    @property
    def is_open(self) -> bool:
        return self.capture is not None

    # get the file name
    @property
    def file_name(self) -> str:
        if not self.file_path:
            return ""
        return Path(self.file_path).name

    # open a new video
    def open(self, file_path: str) -> bool:
        self.release()

        capture = cv2.VideoCapture(file_path)
        if not capture.isOpened():
            return False

        self.capture = capture
        self.file_path = file_path
        self.total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))

        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.video_size = (width, height)

        fps = capture.get(cv2.CAP_PROP_FPS)
        if fps and fps > 0:
            self.fps = fps
            self.frame_delay_ms = max(15, int(1000 / fps))
        else:
            self.fps = 30.0
            self.frame_delay_ms = 33

        success, frame = capture.read()
        if not success:
            self.release()
            return False

        self.current_frame = frame
        self.current_frame_index = int(capture.get(cv2.CAP_PROP_POS_FRAMES))
        self.ended = False
        return True

    # read the next frame
    def read_next(self) -> bool:
        if self.capture is None:
            return False

        success, frame = self.capture.read()
        if not success:
            self.ended = True
            return False

        self.current_frame = frame
        self.current_frame_index = int(self.capture.get(cv2.CAP_PROP_POS_FRAMES))
        self.ended = False
        return True

    # jump to a frame
    def seek(self, frame_number: int) -> bool:
        if self.capture is None:
            return False

        max_frame = self.total_frames if self.total_frames > 0 else 1
        target_frame = max(1, min(frame_number, max_frame))

        self.capture.set(cv2.CAP_PROP_POS_FRAMES, target_frame - 1)
        success, frame = self.capture.read()
        if not success:
            return False

        self.current_frame = frame
        self.current_frame_index = int(self.capture.get(cv2.CAP_PROP_POS_FRAMES))
        if self.current_frame_index <= 0:
            self.current_frame_index = target_frame
        self.ended = False
        return True

    # restart from frame one
    def restart(self) -> bool:
        return self.seek(1)

    # close the file
    def release(self) -> None:
        if self.capture is not None:
            self.capture.release()
            self.capture = None

        self.file_path = ""
        self.current_frame = None
        self.current_frame_index = 0
        self.total_frames = 0
        self.fps = 30.0
        self.frame_delay_ms = 33
        self.video_size = (0, 0)
        self.ended = False
