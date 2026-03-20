from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path

import cv2

from detector_pipeline import write_frame_image


Point = tuple[int, int]


@dataclass
class VideoLabels:
    # labels for one video
    video_path: str
    labels: dict[int, Point] = field(default_factory=dict)

    # set one label
    def set_label(self, frame_index: int, point: Point) -> None:
        self.labels[frame_index] = point

    # clear one label
    def clear_label(self, frame_index: int) -> None:
        self.labels.pop(frame_index, None)

    # read one label
    def label_for_frame(self, frame_index: int) -> Point | None:
        return self.labels.get(frame_index)

    # list labels in order
    def ordered_labels(self) -> list[tuple[int, Point]]:
        return sorted(self.labels.items(), key=lambda item: item[0])

    # list only points
    def ordered_points(self) -> list[Point]:
        return [point for _, point in self.ordered_labels()]

    # count labels
    def label_count(self) -> int:
        return len(self.labels)


@dataclass
class DatasetProject:
    # full dataset project
    model_path: str = ""
    last_video_path: str = ""
    videos: dict[str, VideoLabels] = field(default_factory=dict)

    # get or create one video entry
    def ensure_video(self, video_path: str) -> VideoLabels:
        if video_path not in self.videos:
            self.videos[video_path] = VideoLabels(video_path=video_path)
        self.last_video_path = video_path
        return self.videos[video_path]

    # read one video entry
    def video_entry(self, video_path: str) -> VideoLabels | None:
        return self.videos.get(video_path)

    # count all labels
    def total_label_count(self) -> int:
        return sum(video.label_count() for video in self.videos.values())

    # count all videos
    def video_count(self) -> int:
        return len(self.videos)

    # save one project file
    def save(self, project_path: str) -> None:
        payload = {
            "model_path": self.model_path,
            "last_video_path": self.last_video_path,
            "videos": {
                video_path: {
                    "labels": {
                        str(frame_index): [point[0], point[1]]
                        for frame_index, point in video.ordered_labels()
                    }
                }
                for video_path, video in sorted(self.videos.items())
            },
        }
        Path(project_path).write_text(
            json.dumps(payload, indent=2),
            encoding="utf-8",
        )

    # load one project file
    @classmethod
    def load(cls, project_path: str) -> "DatasetProject":
        payload = json.loads(Path(project_path).read_text(encoding="utf-8"))

        # support the old one-video format
        if "videos" not in payload:
            video_path = payload.get("video_path", "")
            labels = {
                int(frame_index): (int(point[0]), int(point[1]))
                for frame_index, point in payload.get("labels", {}).items()
            }
            project = cls(
                model_path=payload.get("model_path", ""),
                last_video_path=video_path,
            )
            if video_path:
                project.videos[video_path] = VideoLabels(
                    video_path=video_path,
                    labels=labels,
                )
            return project

        videos: dict[str, VideoLabels] = {}
        for video_path, video_payload in payload.get("videos", {}).items():
            labels = {
                int(frame_index): (int(point[0]), int(point[1]))
                for frame_index, point in video_payload.get("labels", {}).items()
            }
            videos[video_path] = VideoLabels(
                video_path=video_path,
                labels=labels,
            )

        return cls(
            model_path=payload.get("model_path", ""),
            last_video_path=payload.get("last_video_path", ""),
            videos=videos,
        )

    # export all labels to one yolo dataset
    def export_yolo_dataset(
        self,
        output_dir: str,
        box_size: int = 24,
        val_fraction: float = 0.2,
        split_seed: int = 7,
    ) -> tuple[int, str]:
        labeled_videos = [
            video
            for video in self.videos.values()
            if video.video_path and video.labels
        ]
        if not labeled_videos:
            raise ValueError("add labels before exporting a dataset.")

        output_path = Path(output_dir)
        train_images_dir = output_path / "train" / "images"
        train_labels_dir = output_path / "train" / "labels"
        val_images_dir = output_path / "val" / "images"
        val_labels_dir = output_path / "val" / "labels"
        train_images_dir.mkdir(parents=True, exist_ok=True)
        train_labels_dir.mkdir(parents=True, exist_ok=True)
        val_images_dir.mkdir(parents=True, exist_ok=True)
        val_labels_dir.mkdir(parents=True, exist_ok=True)

        export_rows: list[tuple[str, int, Point]] = []
        for video in labeled_videos:
            for frame_index, point in video.ordered_labels():
                export_rows.append((video.video_path, frame_index, point))

        rng = random.Random(split_seed)
        shuffled_rows = list(export_rows)
        rng.shuffle(shuffled_rows)
        val_count = int(round(len(shuffled_rows) * val_fraction))
        if len(shuffled_rows) >= 2:
            val_count = max(1, min(len(shuffled_rows) - 1, val_count))
        else:
            val_count = 0
        val_keys = {(video_path, frame_index) for video_path, frame_index, _ in shuffled_rows[:val_count]}

        exported_count = 0
        half_size = max(4, box_size // 2)

        for video in labeled_videos:
            capture = cv2.VideoCapture(video.video_path)
            if not capture.isOpened():
                continue

            try:
                frame_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
                frame_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
                video_stem = Path(video.video_path).stem

                for frame_index, point in video.ordered_labels():
                    capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index - 1)
                    success, frame = capture.read()
                    if not success:
                        continue

                    image_name = f"{video_stem}_frame_{frame_index:05d}.jpg"
                    label_name = f"{video_stem}_frame_{frame_index:05d}.txt"
                    row_key = (video.video_path, frame_index)
                    if row_key in val_keys:
                        image_path = val_images_dir / image_name
                        label_path = val_labels_dir / label_name
                    else:
                        image_path = train_images_dir / image_name
                        label_path = train_labels_dir / label_name

                    left = max(0, point[0] - half_size)
                    top = max(0, point[1] - half_size)
                    right = min(frame_width - 1, point[0] + half_size)
                    bottom = min(frame_height - 1, point[1] + half_size)

                    box_width = max(1, right - left)
                    box_height = max(1, bottom - top)
                    center_x = (left + right) / 2.0
                    center_y = (top + bottom) / 2.0

                    yolo_line = (
                        f"0 "
                        f"{center_x / frame_width:.6f} "
                        f"{center_y / frame_height:.6f} "
                        f"{box_width / frame_width:.6f} "
                        f"{box_height / frame_height:.6f}\n"
                    )

                    write_frame_image(frame, image_path)
                    label_path.write_text(yolo_line, encoding="utf-8")
                    exported_count += 1
            finally:
                capture.release()

        dataset_yaml = output_path / "dataset.yaml"
        dataset_yaml.write_text(
            "\n".join(
                [
                    f"path: {output_path.as_posix()}",
                    "train: train/images",
                    "val: val/images",
                    "names:",
                    "  0: discus",
                ]
            )
            + "\n",
            encoding="utf-8",
        )

        return exported_count, str(dataset_yaml)
