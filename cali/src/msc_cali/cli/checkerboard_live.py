from __future__ import annotations

import argparse
import queue
import threading
import tkinter as tk
from dataclasses import dataclass

from PIL import Image, ImageTk

from msc_cali.checkerboard import (
    CheckerboardConfig,
    CheckerboardNotFoundError,
    detect_checkerboard_pose,
    draw_checkerboard_detection,
)
from msc_cali.realsense import RealSenseConfig, RealSenseD435f


@dataclass(frozen=True)
class RenderedFrame:
    image: object
    status: str


class CheckerboardWorker(threading.Thread):
    def __init__(self, camera_config: RealSenseConfig, board_config: CheckerboardConfig) -> None:
        super().__init__(name="checkerboard-worker", daemon=True)
        self.camera_config = camera_config
        self.board_config = board_config
        self.stop_event = threading.Event()
        self.frames: queue.Queue[RenderedFrame] = queue.Queue(maxsize=1)

    def publish(self, item: RenderedFrame) -> None:
        try:
            self.frames.get_nowait()
        except queue.Empty:
            pass
        try:
            self.frames.put_nowait(item)
        except queue.Full:
            pass

    def run(self) -> None:
        try:
            with RealSenseD435f(self.camera_config) as camera:
                while not self.stop_event.is_set():
                    frame = camera.capture()
                    try:
                        detection = detect_checkerboard_pose(
                            frame.rgb, frame.intrinsics, self.board_config
                        )
                        image = draw_checkerboard_detection(frame.rgb, detection, self.board_config)
                        status = (
                            f"DETECTED {self.board_config.columns}x{self.board_config.rows} | "
                            f"RMSE {detection.reprojection_rmse_px:.2f}px | "
                            f"margin {detection.minimum_margin_px:.0f}px | "
                            f"distance {detection.transform_camera_board[2, 3]:.3f}m"
                        )
                    except CheckerboardNotFoundError as exc:
                        image = frame.rgb
                        status = f"NOT DETECTED: {exc}"
                    self.publish(RenderedFrame(image, status))
        except Exception as exc:
            self.publish(RenderedFrame(None, f"ERROR: {type(exc).__name__}: {exc}"))

    def stop(self) -> None:
        self.stop_event.set()


class Viewer:
    def __init__(self, root: tk.Tk, worker: CheckerboardWorker) -> None:
        self.root = root
        self.worker = worker
        self.photo: ImageTk.PhotoImage | None = None
        self.closed = False
        root.title("D435f checkerboard calibration (9x6 internal corners, 24 mm)")
        root.configure(background="#181818")
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.bind("<Escape>", lambda _event: self.close())
        self.image_label = tk.Label(root, background="#181818")
        self.image_label.pack(padx=8, pady=(8, 2))
        self.status = tk.StringVar(value="Starting checkerboard detector...")
        tk.Label(root, textvariable=self.status, foreground="white", background="#181818", font=("Segoe UI", 12, "bold")).pack(fill="x", padx=10, pady=(2, 8))
        worker.start()
        root.after(30, self.refresh)

    def refresh(self) -> None:
        if self.closed:
            return
        newest = None
        while True:
            try:
                newest = self.worker.frames.get_nowait()
            except queue.Empty:
                break
        if newest is not None:
            self.status.set(newest.status)
            if newest.image is not None:
                image = Image.fromarray(newest.image, mode="RGB")
                maximum_width = max(960, self.root.winfo_screenwidth() - 80)
                maximum_height = max(540, self.root.winfo_screenheight() - 160)
                scale = min(maximum_width / image.width, maximum_height / image.height, 1.0)
                if scale < 1.0:
                    image = image.resize((int(image.width * scale), int(image.height * scale)), Image.Resampling.LANCZOS)
                self.photo = ImageTk.PhotoImage(image)
                self.image_label.configure(image=self.photo)
        root_after = 30
        self.root.after(root_after, self.refresh)

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        self.worker.stop()
        self.root.after(100, self._finish_close)

    def _finish_close(self) -> None:
        if self.worker.is_alive():
            self.root.after(100, self._finish_close)
            return
        self.root.destroy()


def main() -> int:
    parser = argparse.ArgumentParser(description="Live D435f checkerboard-pose verification.")
    parser.add_argument("--serial", default="242322072812")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--columns", type=int, default=9)
    parser.add_argument("--rows", type=int, default=6)
    parser.add_argument("--square-size-m", type=float, default=0.024)
    args = parser.parse_args()
    root = tk.Tk()
    worker = CheckerboardWorker(
        RealSenseConfig(
            serial=args.serial,
            color_width=args.width,
            color_height=args.height,
            depth_width=args.width,
            depth_height=args.height,
            fps=args.fps,
            warmup_frames=15,
        ),
        CheckerboardConfig(args.columns, args.rows, args.square_size_m),
    )
    Viewer(root, worker)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
