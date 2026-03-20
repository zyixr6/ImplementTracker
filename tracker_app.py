import math
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
from PIL import Image, ImageTk

from detector_pipeline import NullDetector, build_detector
from overlay_renderer import OverlayRenderer
from project_store import DatasetProject, VideoLabels
from trajectory_tracker import DetectionReviewTrack
from video_session import VideoSession


# main window
class TrackerApp:
    # set app state
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Discus Dataset Builder")
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

        # app services
        self.video = VideoSession()
        self.renderer = OverlayRenderer()
        self.project = DatasetProject()
        self.detector = NullDetector()
        self.review_track = DetectionReviewTrack()
        self.detections_by_frame: dict[int, list] = {}
        self.project_path = ""
        self.current_video_entry: VideoLabels | None = None

        # ui state
        self.playing = False
        self.after_id = None
        self.seek_after_id = None
        self.pending_seek_frame = None
        self.resume_after_seek = False
        self.seek_dragging = False
        self.updating_seek = False
        self.photo_image = None
        self.display_size = (0, 0)
        self.image_offset = (0, 0)
        self.view_rect = (0, 0, 0, 0)
        self.seek_var = tk.DoubleVar(value=1.0)
        self.auto_advance_var = tk.BooleanVar(value=True)
        self.debug_view_var = tk.BooleanVar(value=False)
        self.zoom_factor = 1.0
        self.zoom_center = (0.5, 0.5)
        self.pan_start_canvas: tuple[int, int] | None = None
        self.pan_start_center: tuple[float, float] | None = None
        self.pan_dragging = False

        # text labels
        self.frame_var = tk.StringVar(value="Frame: 0 / 0")
        self.label_var = tk.StringVar(value="Labels: 0 / 0")
        self.video_count_var = tk.StringVar(value="Videos: 0")
        self.model_var = tk.StringVar(value="Model: none")
        self.status_var = tk.StringVar(value="Load a video or open a project to begin.")

        self._build_ui()
        self._center_window(1440, 920)
        self._show_placeholder("Load a video or open a project to begin.")

    # build the widgets
    def _build_ui(self) -> None:
        main_frame = ttk.Frame(self.root, padding=12)
        main_frame.pack(fill="both", expand=True)

        controls_frame = ttk.Frame(main_frame)
        controls_frame.pack(fill="x")

        self.load_button = ttk.Button(
            controls_frame,
            text="Load Video",
            command=self.load_video,
        )
        self.load_button.pack(side="left", padx=(0, 8))

        self.open_project_button = ttk.Button(
            controls_frame,
            text="Open Project",
            command=self.open_project,
        )
        self.open_project_button.pack(side="left", padx=(0, 8))

        self.save_project_button = ttk.Button(
            controls_frame,
            text="Save Project",
            command=self.save_project,
        )
        self.save_project_button.pack(side="left", padx=(0, 8))

        self.export_button = ttk.Button(
            controls_frame,
            text="Export YOLO",
            command=self.export_dataset,
            state="disabled",
        )
        self.export_button.pack(side="left", padx=(0, 8))

        self.load_model_button = ttk.Button(
            controls_frame,
            text="Load Model",
            command=self.load_model,
        )
        self.load_model_button.pack(side="left", padx=(0, 8))

        self.run_detector_button = ttk.Button(
            controls_frame,
            text="Run Detector",
            command=self.run_detector,
            state="disabled",
        )
        self.run_detector_button.pack(side="left", padx=(0, 8))

        self.auto_label_button = ttk.Button(
            controls_frame,
            text="Auto Label",
            command=self.auto_label_from_review,
            state="disabled",
        )
        self.auto_label_button.pack(side="left", padx=(0, 8))

        self.play_button = ttk.Button(
            controls_frame,
            text="Play",
            command=self.toggle_playback,
            state="disabled",
        )
        self.play_button.pack(side="left", padx=(0, 8))

        self.rewind_button = ttk.Button(
            controls_frame,
            text="Rewind 1s",
            command=self.rewind_video,
            state="disabled",
        )
        self.rewind_button.pack(side="left", padx=(0, 8))

        self.forward_button = ttk.Button(
            controls_frame,
            text="Forward 1s",
            command=self.forward_video,
            state="disabled",
        )
        self.forward_button.pack(side="left", padx=(0, 8))

        self.clear_label_button = ttk.Button(
            controls_frame,
            text="Clear Label",
            command=self.clear_current_label,
            state="disabled",
        )
        self.clear_label_button.pack(side="left", padx=(0, 12))

        self.zoom_in_button = ttk.Button(
            controls_frame,
            text="Zoom +",
            command=lambda: self.adjust_zoom(1.25),
            state="disabled",
        )
        self.zoom_in_button.pack(side="left", padx=(0, 8))

        self.zoom_out_button = ttk.Button(
            controls_frame,
            text="Zoom -",
            command=lambda: self.adjust_zoom(0.8),
            state="disabled",
        )
        self.zoom_out_button.pack(side="left", padx=(0, 8))

        self.reset_zoom_button = ttk.Button(
            controls_frame,
            text="Reset Zoom",
            command=self.reset_zoom,
            state="disabled",
        )
        self.reset_zoom_button.pack(side="left", padx=(0, 12))

        options_frame = ttk.Frame(main_frame)
        options_frame.pack(fill="x", pady=(10, 0))

        ttk.Checkbutton(
            options_frame,
            text="Auto next after label",
            variable=self.auto_advance_var,
        ).pack(side="left", padx=(0, 16))

        ttk.Checkbutton(
            options_frame,
            text="Debug review text",
            variable=self.debug_view_var,
            command=self._refresh_video_if_ready,
        ).pack(side="left")

        ttk.Label(options_frame, textvariable=self.frame_var).pack(side="left", padx=(16, 16))
        ttk.Label(options_frame, textvariable=self.label_var).pack(side="left", padx=(0, 16))
        ttk.Label(options_frame, textvariable=self.video_count_var).pack(side="left", padx=(0, 16))
        ttk.Label(options_frame, textvariable=self.model_var).pack(side="left", padx=(0, 16))
        ttk.Label(options_frame, textvariable=self.status_var).pack(side="left")

        video_frame = ttk.Frame(main_frame)
        video_frame.pack(fill="both", expand=True, pady=(12, 0))

        self.video_canvas = tk.Canvas(
            video_frame,
            width=self.renderer.max_width,
            height=self.renderer.max_height,
            bg="black",
            highlightthickness=1,
            highlightbackground="#444444",
            cursor="crosshair",
        )
        self.video_canvas.pack(fill="both", expand=True)
        self.video_canvas.bind("<Button-1>", self.on_video_click)
        self.video_canvas.bind("<ButtonPress-3>", self.on_pan_press)
        self.video_canvas.bind("<B3-Motion>", self.on_pan_drag)
        self.video_canvas.bind("<ButtonRelease-3>", self.on_pan_release)
        self.video_canvas.bind("<Configure>", self.on_canvas_resize)
        self.video_canvas.bind("<MouseWheel>", self.on_mouse_wheel)

        timeline_frame = ttk.Frame(main_frame)
        timeline_frame.pack(fill="x", pady=(10, 0))

        ttk.Label(timeline_frame, text="Timeline").pack(side="left", padx=(0, 8))
        self.seek_scale = ttk.Scale(
            timeline_frame,
            from_=1,
            to=1,
            orient="horizontal",
            variable=self.seek_var,
            command=self.on_seek_slider,
        )
        self.seek_scale.pack(side="left", fill="x", expand=True)
        self.seek_scale.state(["disabled"])
        self.seek_scale.bind("<ButtonPress-1>", self.on_seek_press)
        self.seek_scale.bind("<ButtonRelease-1>", self.on_seek_release)

    # load a new video
    def load_video(self) -> None:
        file_path = filedialog.askopenfilename(
            title="Select a video file",
            filetypes=[
                ("Video Files", "*.mp4 *.avi *.mov *.mkv *.wmv"),
                ("All Files", "*.*"),
            ],
        )
        if not file_path:
            return

        if not self.video.open(file_path):
            messagebox.showerror("Load Video", "Unable to open the selected video.")
            return

        self._stop_playback()
        self.current_video_entry = self.project.ensure_video(file_path)
        self.detections_by_frame.clear()
        self.review_track.clear()
        self.reset_zoom(refresh=False)
        self.seek_scale.configure(from_=1, to=max(self.video.total_frames, 1))
        self.status_var.set("Video loaded. click the discus to label the current frame.")
        self._set_video_controls_enabled(True)
        self._refresh_video_panel()

    # open a saved project
    def open_project(self) -> None:
        file_path = filedialog.askopenfilename(
            title="Open a project file",
            filetypes=[("Project Files", "*.json"), ("All Files", "*.*")],
        )
        if not file_path:
            return

        try:
            project = DatasetProject.load(file_path)
        except Exception as error:
            messagebox.showerror("Open Project", f"Unable to read project file.\n\n{error}")
            return

        if not project.videos:
            messagebox.showerror("Open Project", "The project file does not contain any videos.")
            return

        self._stop_playback()
        self.project = project
        self.project_path = file_path
        self.detections_by_frame.clear()
        self.review_track.clear()
        self.reset_zoom(refresh=False)
        self._restore_detector_from_project()
        if not self._open_last_or_first_project_video():
            self._set_video_controls_enabled(False)
            self.status_var.set("Project opened. load one of the project videos to continue.")
            self._show_placeholder("Project opened. load one of the saved videos.")
            self._update_project_stats()
            return

        self.status_var.set("Project opened. click to edit labels or run the detector.")
        self._refresh_video_panel()

    # save the current project
    def save_project(self) -> None:
        if not self.project.videos:
            messagebox.showerror("Save Project", "Load a video before saving a project.")
            return

        if not self.project_path:
            file_path = filedialog.asksaveasfilename(
                title="Save project",
                defaultextension=".json",
                filetypes=[("Project Files", "*.json"), ("All Files", "*.*")],
            )
            if not file_path:
                return
            self.project_path = file_path

        self.project.model_path = getattr(self.detector, "model_path", self.project.model_path)
        if self.video.file_path:
            self.project.last_video_path = self.video.file_path
        try:
            self.project.save(self.project_path)
        except Exception as error:
            messagebox.showerror("Save Project", f"Unable to save project.\n\n{error}")
            return

        self.status_var.set(f"Project saved: {Path(self.project_path).name}")
        self._update_project_stats()

    # export labeled frames for yolo training
    def export_dataset(self) -> None:
        if self.project.total_label_count() <= 0:
            messagebox.showerror("Export YOLO", "Add labels before exporting a dataset.")
            return

        output_dir = filedialog.askdirectory(title="Choose an export folder")
        if not output_dir:
            return

        try:
            exported_count, dataset_yaml = self.project.export_yolo_dataset(output_dir)
        except Exception as error:
            messagebox.showerror("Export YOLO", f"Unable to export dataset.\n\n{error}")
            return

        self.status_var.set(f"Exported {exported_count} labeled frames.")
        messagebox.showinfo(
            "Export YOLO",
            f"Exported {exported_count} labeled frames.\n\nDataset file:\n{dataset_yaml}",
        )

    # load an optional trained detector
    def load_model(self) -> None:
        file_path = filedialog.askopenfilename(
            title="Select a model file",
            filetypes=[
                ("Model Files", "*.pt *.onnx"),
                ("All Files", "*.*"),
            ],
        )
        if not file_path:
            return

        detector, message = build_detector(file_path)
        self.detector = detector
        if detector.name != "no detector":
            self.project.model_path = file_path
        self.model_var.set(f"Model: {detector.name}")
        self.status_var.set(message)
        self._update_project_stats()

    # run detector review over the whole video
    def run_detector(self) -> None:
        if not self.video.is_open:
            messagebox.showerror("Run Detector", "Load a video before running the detector.")
            return

        if self.detector.name == "no detector":
            messagebox.showerror(
                "Run Detector",
                "Load a trained model first. The app is designed to export labeled data for training, then review model output here.",
            )
            return

        self._stop_playback()
        self.status_var.set("Running detector over the video. this may take a moment.")
        self.root.update_idletasks()

        detections_by_frame: dict[int, list] = {}
        capture = cv2.VideoCapture(self.video.file_path)
        if not capture.isOpened():
            messagebox.showerror("Run Detector", "Could not reopen the video for inference.")
            return

        try:
            frame_index = 0
            while True:
                success, frame = capture.read()
                if not success:
                    break

                frame_index += 1
                detections_by_frame[frame_index] = self.detector.detect(frame)
                if frame_index % 20 == 0:
                    self.status_var.set(f"Running detector on frame {frame_index}...")
                    self.root.update_idletasks()
        except Exception as error:
            capture.release()
            messagebox.showerror("Run Detector", f"Detector run failed.\n\n{error}")
            return
        finally:
            capture.release()

        self.detections_by_frame = detections_by_frame
        self.review_track.build(detections_by_frame, self.video.total_frames)
        self.status_var.set("Detector review is ready.")
        self._update_project_stats()
        self._refresh_video_panel()

    # copy review track points into labels
    def auto_label_from_review(self) -> None:
        labeled_count = 0
        for frame_index in range(1, self.video.total_frames + 1):
            point = self.review_track.point_for_frame(frame_index)
            if point is None:
                continue
            if self.current_video_entry is None:
                continue
            if self.current_video_entry.label_for_frame(frame_index) is not None:
                continue
            self.current_video_entry.set_label(frame_index, point)
            labeled_count += 1

        self._update_project_stats()
        self.status_var.set(f"Auto labeled {labeled_count} frames from detector review.")
        self._refresh_video_if_ready()

    # play or pause the video
    def toggle_playback(self) -> None:
        if not self.video.is_open:
            return

        if self.playing:
            self._stop_playback()
            self.status_var.set("Paused.")
            return

        if self.video.ended and not self.video.restart():
            self.status_var.set("Unable to restart the video.")
            return

        self.playing = True
        self.play_button.config(text="Pause")
        self.status_var.set("Playing.")
        self.after_id = self.root.after(self.video.frame_delay_ms, self._process_next_frame)

    # jump back one second
    def rewind_video(self) -> None:
        self._step_video(-self._seek_step_frames())

    # jump forward one second
    def forward_video(self) -> None:
        self._step_video(self._seek_step_frames())

    # clear the label on the current frame
    def clear_current_label(self) -> None:
        if not self.video.is_open:
            return

        if self.current_video_entry is None:
            return
        self.current_video_entry.clear_label(self.video.current_frame_index)
        self._update_project_stats()
        self.status_var.set(f"Cleared label on frame {self.video.current_frame_index}.")
        self._refresh_video_panel()

    # label the current frame
    def on_video_click(self, event: tk.Event) -> None:
        if self.video.current_frame is None:
            return

        point = self._display_to_frame_coords(event.x, event.y)
        if point is None:
            return

        self._set_zoom_center_from_frame_point(point)
        if self.current_video_entry is None:
            self.current_video_entry = self.project.ensure_video(self.video.file_path)
        self.current_video_entry.set_label(self.video.current_frame_index, point)
        self.status_var.set(f"Labeled frame {self.video.current_frame_index}.")
        self._update_project_stats()
        self._refresh_video_panel()

        if self.auto_advance_var.get():
            self._step_video(1)

    # begin right drag pan
    def on_pan_press(self, event: tk.Event) -> None:
        if self.video.current_frame is None:
            return

        self.pan_start_canvas = (event.x, event.y)
        self.pan_start_center = self.zoom_center
        self.pan_dragging = False

    # pan the zoomed view
    def on_pan_drag(self, event: tk.Event) -> None:
        if (
            self.video.current_frame is None
            or self.zoom_factor <= 1.0
            or self.pan_start_canvas is None
            or self.pan_start_center is None
        ):
            return

        display_width, display_height = self.display_size
        left, top, right, bottom = self.view_rect
        frame_width, frame_height = self.video.video_size
        visible_width = max(1, right - left)
        visible_height = max(1, bottom - top)
        if display_width <= 0 or display_height <= 0 or frame_width <= 0 or frame_height <= 0:
            return

        delta_x = event.x - self.pan_start_canvas[0]
        delta_y = event.y - self.pan_start_canvas[1]
        move_x = (delta_x / display_width) * visible_width
        move_y = (delta_y / display_height) * visible_height
        center_x = self.pan_start_center[0] * frame_width
        center_y = self.pan_start_center[1] * frame_height
        next_center_x = max(0.0, min(frame_width - 1, center_x - move_x))
        next_center_y = max(0.0, min(frame_height - 1, center_y - move_y))
        self.zoom_center = (
            next_center_x / frame_width,
            next_center_y / frame_height,
        )
        self.pan_dragging = True
        self._refresh_video_panel()

    # finish pan or clear one label
    def on_pan_release(self, _event: tk.Event) -> None:
        if self.pan_start_canvas is None:
            return

        should_clear = not self.pan_dragging
        self.pan_start_canvas = None
        self.pan_start_center = None
        self.pan_dragging = False
        if should_clear:
            self.clear_current_label()

    # refresh on resize
    def on_canvas_resize(self, _event: tk.Event) -> None:
        self._refresh_video_if_ready()

    # zoom around the mouse cursor
    def on_mouse_wheel(self, event: tk.Event) -> None:
        if self.video.current_frame is None:
            return

        focus_point = self._display_to_frame_coords(event.x, event.y)
        if focus_point is not None:
            frame_width, frame_height = self.video.video_size
            if frame_width > 0 and frame_height > 0:
                self.zoom_center = (
                    focus_point[0] / frame_width,
                    focus_point[1] / frame_height,
                )

        if event.delta > 0:
            self.adjust_zoom(1.25)
        elif event.delta < 0:
            self.adjust_zoom(0.8)

    # start a drag seek
    def on_seek_press(self, _event: tk.Event) -> None:
        if not self.video.is_open:
            return

        self.seek_dragging = True
        self._cancel_pending_seek()
        self.resume_after_seek = self.playing
        if self.playing:
            self._stop_playback()

    # seek while dragging
    def on_seek_slider(self, value: str) -> None:
        if not self.video.is_open or self.updating_seek:
            return

        self._cancel_pending_seek()
        self.pending_seek_frame = int(float(value))
        self.seek_after_id = self.root.after(35, self._apply_pending_seek)

    # finish a drag seek
    def on_seek_release(self, _event: tk.Event) -> None:
        if not self.video.is_open:
            return

        self.seek_dragging = False
        self._cancel_pending_seek()
        self._seek_to_frame(int(round(self.seek_var.get())))
        if self.resume_after_seek and not self.video.ended:
            self.toggle_playback()
        self.resume_after_seek = False

    # apply one delayed seek
    def _apply_pending_seek(self) -> None:
        self.seek_after_id = None
        if self.pending_seek_frame is None:
            return

        frame_number = self.pending_seek_frame
        self.pending_seek_frame = None
        self._seek_to_frame(frame_number)

    # clear one seek timer
    def _cancel_pending_seek(self) -> None:
        if self.seek_after_id is not None:
            self.root.after_cancel(self.seek_after_id)
            self.seek_after_id = None
        self.pending_seek_frame = None

    # advance playback one frame
    def _process_next_frame(self) -> None:
        self.after_id = None
        if not self.playing or not self.video.is_open:
            return

        if not self.video.read_next():
            self.playing = False
            self.play_button.config(text="Play")
            self.status_var.set("End of video. Press Play to restart.")
            return

        self._refresh_video_panel()
        self.after_id = self.root.after(self.video.frame_delay_ms, self._process_next_frame)

    # stop timer playback
    def _stop_playback(self) -> None:
        self.playing = False
        if self.after_id is not None:
            self.root.after_cancel(self.after_id)
            self.after_id = None
        self.play_button.config(text="Play")

    # step by a frame span
    def _step_video(self, delta_frames: int) -> None:
        if not self.video.is_open:
            return

        was_playing = self.playing
        if was_playing:
            self._stop_playback()

        self._seek_to_frame(self.video.current_frame_index + delta_frames)
        if was_playing:
            self.toggle_playback()

    # convert one second to frames
    def _seek_step_frames(self) -> int:
        return max(1, int(round(self.video.fps)))

    # jump to one frame
    def _seek_to_frame(self, frame_number: int) -> bool:
        if not self.video.is_open:
            return False

        if not self.video.seek(frame_number):
            return False

        self._refresh_video_panel()
        return True

    # draw the current frame
    def _refresh_video_panel(self) -> None:
        if self.video.current_frame is None:
            return

        current_frame_index = self.video.current_frame_index
        current_label = None
        label_points: list[tuple[int, int]] = []
        if self.current_video_entry is not None:
            current_label = self.current_video_entry.label_for_frame(current_frame_index)
            label_points = self.current_video_entry.ordered_points()
        current_detections = self.detections_by_frame.get(current_frame_index, [])
        track_point = self.review_track.point_for_frame(current_frame_index)
        track_point_estimated = self.review_track.is_estimated_frame(current_frame_index)
        confirmed_track_points = self.review_track.confirmed_points(current_frame_index)
        estimated_track_points = self.review_track.estimated_points(current_frame_index)
        curve_points = self.review_track.curve_points(current_frame_index)
        debug_lines = self._build_debug_lines(current_frame_index)

        frame_with_overlay = self.renderer.draw(
            self.video.current_frame,
            current_label,
            label_points,
            current_detections,
            track_point,
            track_point_estimated,
            confirmed_track_points,
            estimated_track_points,
            curve_points,
            debug_lines,
        )
        frame_with_overlay = self._apply_zoom(frame_with_overlay)

        rgb_frame = cv2.cvtColor(frame_with_overlay, cv2.COLOR_BGR2RGB)
        canvas_width = self.video_canvas.winfo_width()
        canvas_height = self.video_canvas.winfo_height()
        if canvas_width <= 1 or canvas_height <= 1:
            canvas_width = self.renderer.max_width
            canvas_height = self.renderer.max_height

        display_frame, self.display_size = self.renderer.resize_for_display(
            rgb_frame,
            canvas_width,
            canvas_height,
            allow_upscale=self.zoom_factor > 1.0,
        )
        self.image_offset = (
            max(0, (canvas_width - self.display_size[0]) // 2),
            max(0, (canvas_height - self.display_size[1]) // 2),
        )

        image = Image.fromarray(display_frame)
        self.photo_image = ImageTk.PhotoImage(image=image)
        self.video_canvas.delete("all")
        self.video_canvas.create_image(
            canvas_width // 2,
            canvas_height // 2,
            anchor="center",
            image=self.photo_image,
        )

        self._update_project_stats()
        self._update_seek_slider()

    # rebuild info labels
    def _update_project_stats(self) -> None:
        total = self.video.total_frames if self.video.total_frames > 0 else 0
        self.frame_var.set(f"Frame: {self.video.current_frame_index} / {total}")
        current_labels = 0
        if self.current_video_entry is not None:
            current_labels = self.current_video_entry.label_count()
        self.label_var.set(f"Labels: {current_labels} / {self.project.total_label_count()}")
        self.video_count_var.set(f"Videos: {self.project.video_count()}")
        self.model_var.set(f"Model: {self.detector.name}")
        self.export_button.config(
            state="normal" if self.project.total_label_count() > 0 else "disabled",
        )
        self.clear_label_button.config(
            state="normal" if self.video.is_open and self.current_video_entry is not None else "disabled",
        )
        self.run_detector_button.config(
            state="normal" if self.video.is_open and self.detector.name != "no detector" else "disabled",
        )
        self.auto_label_button.config(
            state="normal" if self.video.is_open and bool(self.detections_by_frame) else "disabled",
        )
        zoom_state = "normal" if self.video.is_open else "disabled"
        self.zoom_in_button.config(state=zoom_state)
        self.zoom_out_button.config(state=zoom_state)
        self.reset_zoom_button.config(state=zoom_state)

    # keep the scrubber in sync
    def _update_seek_slider(self) -> None:
        if self.seek_dragging:
            return

        self.updating_seek = True
        try:
            self.seek_var.set(max(1, self.video.current_frame_index))
        finally:
            self.updating_seek = False

    # map canvas coords to frame coords
    def _display_to_frame_coords(self, x: int, y: int):
        display_width, display_height = self.display_size
        left, top, right, bottom = self.view_rect
        frame_width = max(1, right - left)
        frame_height = max(1, bottom - top)
        offset_x, offset_y = self.image_offset
        if (
            display_width <= 0
            or display_height <= 0
            or frame_width <= 0
            or frame_height <= 0
        ):
            return None

        local_x = x - offset_x
        local_y = y - offset_y
        if (
            local_x < 0
            or local_y < 0
            or local_x >= display_width
            or local_y >= display_height
        ):
            return None

        scale_x = frame_width / display_width
        scale_y = frame_height / display_height
        frame_x = left + min(frame_width - 1, int(local_x * scale_x))
        frame_y = top + min(frame_height - 1, int(local_y * scale_y))
        return frame_x, frame_y

    # load model path stored in project
    def _restore_detector_from_project(self) -> None:
        if not self.project.model_path:
            self.detector = NullDetector()
            self.model_var.set("Model: none")
            return

        detector, message = build_detector(self.project.model_path)
        self.detector = detector
        self.model_var.set(f"Model: {detector.name}")
        self.status_var.set(message)

    # reopen the last used project video
    def _open_last_or_first_project_video(self) -> bool:
        candidate_paths: list[str] = []
        if self.project.last_video_path:
            candidate_paths.append(self.project.last_video_path)
        candidate_paths.extend(
            [
                video_path
                for video_path in sorted(self.project.videos.keys())
                if video_path != self.project.last_video_path
            ]
        )

        for video_path in candidate_paths:
            if not Path(video_path).exists():
                continue
            if not self.video.open(video_path):
                continue
            self.current_video_entry = self.project.ensure_video(video_path)
            self.seek_scale.configure(from_=1, to=max(self.video.total_frames, 1))
            self._set_video_controls_enabled(True)
            return True

        self.current_video_entry = None
        return False

    # add optional review text
    def _build_debug_lines(self, frame_index: int) -> list[str]:
        if not self.debug_view_var.get():
            return []

        lines = [
            "left click: label discus center",
            "right drag: pan zoom",
            "right click: clear label",
            f"frame detections: {len(self.detections_by_frame.get(frame_index, []))}",
        ]
        track_point = self.review_track.point_for_frame(frame_index)
        if track_point is not None:
            mode = "estimated" if self.review_track.is_estimated_frame(frame_index) else "confirmed"
            lines.append(f"review track: {mode} {track_point}")
        lines.append(f"zoom: {self.zoom_factor:.2f}x")
        return lines

    # place the window in the middle
    def _center_window(self, width: int, height: int) -> None:
        self.root.update_idletasks()
        screen_width = self.root.winfo_screenwidth()
        screen_height = self.root.winfo_screenheight()
        position_x = max(0, (screen_width - width) // 2)
        position_y = max(0, (screen_height - height) // 2)
        self.root.geometry(f"{width}x{height}+{position_x}+{position_y}")
        self.root.minsize(1120, 760)

    # show text before load
    def _show_placeholder(self, text: str) -> None:
        canvas_width = self.video_canvas.winfo_width()
        canvas_height = self.video_canvas.winfo_height()
        if canvas_width <= 1 or canvas_height <= 1:
            canvas_width = self.renderer.max_width
            canvas_height = self.renderer.max_height

        self.video_canvas.delete("all")
        self.video_canvas.create_text(
            canvas_width // 2,
            canvas_height // 2,
            text=text,
            fill="white",
            font=("Segoe UI", 18, "bold"),
        )

    # enable or disable player controls
    def _set_video_controls_enabled(self, enabled: bool) -> None:
        button_state = "normal" if enabled else "disabled"
        self.play_button.config(state=button_state, text="Play")
        self.rewind_button.config(state=button_state)
        self.forward_button.config(state=button_state)
        self.clear_label_button.config(state=button_state)
        if enabled:
            self.seek_scale.state(["!disabled"])
        else:
            self.seek_scale.state(["disabled"])
        self._update_project_stats()

    # refresh only when frame exists
    def _refresh_video_if_ready(self) -> None:
        if self.video.current_frame is not None:
            self._refresh_video_panel()

    # change the zoom level
    def adjust_zoom(self, factor: float) -> None:
        if self.video.current_frame is None:
            return

        focus_point = self._preferred_zoom_focus_point()
        if focus_point is not None:
            self._set_zoom_center_from_frame_point(focus_point)
        self.zoom_factor = max(1.0, min(6.0, self.zoom_factor * factor))
        if self.zoom_factor <= 1.02:
            self.zoom_factor = 1.0
        self._refresh_video_panel()

    # reset the zoom view
    def reset_zoom(self, refresh: bool = True) -> None:
        self.zoom_factor = 1.0
        self.zoom_center = (0.5, 0.5)
        if refresh:
            self._refresh_video_if_ready()

    # crop the frame for zoom
    def _apply_zoom(self, frame):
        frame_height, frame_width = frame.shape[:2]
        if self.zoom_factor <= 1.0:
            self.view_rect = (0, 0, frame_width, frame_height)
            return frame

        self.zoom_center = (
            max(0.0, min(1.0, self.zoom_center[0])),
            max(0.0, min(1.0, self.zoom_center[1])),
        )
        crop_width = max(40, int(round(frame_width / self.zoom_factor)))
        crop_height = max(40, int(round(frame_height / self.zoom_factor)))
        center_x = int(round(self.zoom_center[0] * frame_width))
        center_y = int(round(self.zoom_center[1] * frame_height))

        left = max(0, min(frame_width - crop_width, center_x - (crop_width // 2)))
        top = max(0, min(frame_height - crop_height, center_y - (crop_height // 2)))
        right = left + crop_width
        bottom = top + crop_height
        self.view_rect = (left, top, right, bottom)
        return frame[top:bottom, left:right]

    # choose the best zoom focus point on the current frame
    def _preferred_zoom_focus_point(self) -> tuple[int, int] | None:
        if self.current_video_entry is not None:
            current_label = self.current_video_entry.label_for_frame(self.video.current_frame_index)
            if current_label is not None:
                return current_label

        track_point = self.review_track.point_for_frame(self.video.current_frame_index)
        if track_point is not None:
            return track_point

        detections = self.detections_by_frame.get(self.video.current_frame_index, [])
        if detections:
            return detections[0].center

        frame_width, frame_height = self.video.video_size
        if frame_width <= 0 or frame_height <= 0:
            return None
        return frame_width // 2, frame_height // 2

    # update the zoom center from one frame point
    def _set_zoom_center_from_frame_point(self, point: tuple[int, int]) -> None:
        frame_width, frame_height = self.video.video_size
        if frame_width <= 0 or frame_height <= 0:
            return

        self.zoom_center = (
            point[0] / frame_width,
            point[1] / frame_height,
        )

    # close the app
    def on_close(self) -> None:
        self._stop_playback()
        self.video.release()
        self.root.destroy()
