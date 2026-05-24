"""Threaded video reader + writer.

`cv2.VideoCapture.read()` and `VideoWriter.write()` are synchronous and
typically dominate 8-15 ms / frame on 1080p H.264 — pure wall-clock that
the GPU pipeline cannot overlap with detection. These tiny wrappers run
both ends in background threads so that decode and encode happen
*concurrently* with YOLO inference and tracking.

Two operating modes:

* **File mode** (default) — back-pressure: reader blocks when the queue
  is full, never drops a frame, signals EOF with a sentinel.
* **Live mode** (`live=True`, used for cameras / RTSP) — drop-oldest:
  reader always overwrites the queue's oldest item, so the consumer
  always sees the *most recent* frame even when YOLO is slower than the
  source fps. Never sends EOF; runs until ``close()``.

Both classes shut down cleanly via ``close()`` and are exception-safe.
"""

from __future__ import annotations

import queue
import threading
import time
from typing import Iterator, Union

import cv2
import numpy as np


VideoSource = Union[str, int]


def parse_video_source(src: str) -> VideoSource:
    """Convert a string source to int (camera index) when applicable.

    * ``"0"`` → ``0`` — camera index
    * ``"1"`` → ``1`` — second camera
    * ``"rtsp://…"`` / ``"http://…"`` / ``"/path/to.mp4"`` → unchanged
    """
    s = str(src).strip()
    if s.isdigit() and len(s) <= 2:
        return int(s)
    return s


def is_live_source(src: VideoSource) -> bool:
    """Anything that isn't a regular file path on disk is treated as live."""
    if isinstance(src, int):
        return True
    s = str(src).lower()
    return s.startswith(("rtsp://", "rtmp://", "http://", "https://", "udp://"))


class ThreadedVideoReader:
    """Background-decoded frames from a file, camera, or stream URL.

    Parameters
    ----------
    source : str or int
        Path to a video file, camera index (e.g. ``0``), or a stream URL.
    queue_size : int
        How many decoded frames to buffer. Higher = smoother under jitter,
        more memory + latency. 4-8 is usually right.
    start_frame : int
        For file sources only — seek the capture to this frame before
        spinning up the background thread.
    max_frames : int or None
        Stop after this many frames. ``None`` = unlimited.
    live : bool
        When True, drops the oldest queued frame when the queue is full
        (rather than blocking the producer). This is the right behavior
        for cameras and RTSP — the consumer always sees the latest frame
        even when YOLO can't keep up with source fps. Never raises EOF.
    camera_width, camera_height, camera_fps : int / float
        Hint to the capture backend (e.g. webcam). Many cameras pick
        the nearest supported mode; the actual size/fps is exposed via
        the ``width`` / ``height`` / ``fps`` attributes.
    """

    _SENTINEL = None

    def __init__(
        self,
        source: VideoSource,
        queue_size: int = 8,
        start_frame: int = 0,
        max_frames: int | None = None,
        live: bool = False,
        camera_width: int = 0,
        camera_height: int = 0,
        camera_fps: float = 0.0,
    ) -> None:
        self.cap = cv2.VideoCapture(source)
        if not self.cap.isOpened():
            raise FileNotFoundError(f"could not open video source: {source}")
        if camera_width > 0:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, camera_width)
        if camera_height > 0:
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, camera_height)
        if camera_fps > 0:
            self.cap.set(cv2.CAP_PROP_FPS, camera_fps)
        # Cameras often default to a deep buffer (5+ frames) which adds
        # 150ms+ of latency. 1 keeps you on the wire.
        if live:
            try:
                self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            except cv2.error:
                pass
        if start_frame > 0 and not live:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.total = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        self.max_frames = max_frames
        self.live = bool(live)
        self.n_dropped = 0
        self.n_emitted = 0

        self._q: queue.Queue[np.ndarray | None] = queue.Queue(maxsize=queue_size)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        n = 0
        consecutive_failures = 0
        while not self._stop.is_set():
            ok, frame = self.cap.read()
            if not ok:
                if self.live and consecutive_failures < 20:
                    # Camera/stream hiccup — back off briefly and retry
                    # instead of declaring EOF. After ~100ms of consecutive
                    # failures we give up (e.g. file source in live mode
                    # has actually hit EOF, or the camera was unplugged).
                    consecutive_failures += 1
                    time.sleep(0.005)
                    continue
                break
            consecutive_failures = 0
            n += 1
            self._publish(frame)
            if self.max_frames is not None and n >= self.max_frames:
                break
        try:
            self._q.put(self._SENTINEL, timeout=1.0)
        except queue.Full:
            pass

    def _publish(self, frame: np.ndarray) -> None:
        if self.live:
            # Drop-oldest semantics: pop the oldest frame if the queue is
            # full so we always serve the most recent one.
            while True:
                try:
                    self._q.put(frame, block=False)
                    return
                except queue.Full:
                    try:
                        self._q.get_nowait()
                        self.n_dropped += 1
                    except queue.Empty:
                        continue
        else:
            try:
                self._q.put(frame, timeout=1.0)
            except queue.Full:
                pass

    def __iter__(self) -> Iterator[np.ndarray]:
        return self

    def __next__(self) -> np.ndarray:
        if self.live and self._stop.is_set() and self._q.empty():
            raise StopIteration
        item = self._q.get()
        if item is self._SENTINEL:
            raise StopIteration
        self.n_emitted += 1
        return item

    def close(self) -> None:
        self._stop.set()
        try:
            while True:
                self._q.get_nowait()
        except queue.Empty:
            pass
        self._thread.join(timeout=2.0)
        self.cap.release()


class ThreadedVideoWriter:
    """Background-encoded frames to an already-opened cv2.VideoWriter.

    The consumer pushes frames and returns immediately. The writer thread
    drains and encodes. `close()` blocks until everything is flushed.
    """

    _SENTINEL = None

    def __init__(self, writer: cv2.VideoWriter, queue_size: int = 8) -> None:
        self.writer = writer
        self._q: queue.Queue[np.ndarray | None] = queue.Queue(maxsize=queue_size)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while True:
            item = self._q.get()
            if item is self._SENTINEL:
                break
            try:
                self.writer.write(item)
            except Exception as e:  # pragma: no cover - codec hiccup
                print(f"[video-out] write error: {e}")
            if self._stop.is_set() and self._q.empty():
                break

    def write(self, frame: np.ndarray) -> None:
        self._q.put(frame)

    def close(self) -> None:
        self._q.put(self._SENTINEL)
        self._thread.join(timeout=10.0)
        self.writer.release()
