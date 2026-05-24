"""Threaded video reader/writer sanity tests."""

from __future__ import annotations

import os
import sys
import tempfile
import time

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

cv2 = pytest.importorskip("cv2")

from trackers.video_io import (
    ThreadedVideoReader, ThreadedVideoWriter,
    is_live_source, parse_video_source,
)


def _write_dummy_video(path: str, n_frames: int = 60, size=(320, 240)) -> None:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    w = cv2.VideoWriter(path, fourcc, 30.0, size)
    if not w.isOpened():
        pytest.skip("no usable codec on this system")
    rng = np.random.default_rng(0)
    for i in range(n_frames):
        frame = rng.integers(0, 255, (size[1], size[0], 3), dtype=np.uint8)
        cv2.putText(frame, str(i), (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        w.write(frame)
    w.release()


def test_threaded_reader_yields_all_frames():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "tmp.mp4")
        _write_dummy_video(p, n_frames=30)

        r = ThreadedVideoReader(p, queue_size=4)
        count = 0
        for frame in r:
            assert frame.ndim == 3 and frame.shape[2] == 3
            count += 1
        r.close()
        assert count == 30


def test_threaded_reader_respects_max_frames():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "tmp.mp4")
        _write_dummy_video(p, n_frames=20)

        r = ThreadedVideoReader(p, queue_size=4, max_frames=5)
        frames = list(r)
        r.close()
        assert len(frames) == 5


def test_parse_video_source_int_strings():
    assert parse_video_source("0") == 0
    assert parse_video_source("1") == 1
    assert parse_video_source("12") == 12
    # Strings that look like longer numbers are NOT camera indices
    # (could be a filename like "123456.mp4").
    assert parse_video_source("12345") == "12345"


def test_parse_video_source_paths_and_urls():
    assert parse_video_source("/tmp/x.mp4") == "/tmp/x.mp4"
    assert parse_video_source("rtsp://1.2.3.4/stream") == "rtsp://1.2.3.4/stream"


def test_is_live_source_classification():
    assert is_live_source(0) is True
    assert is_live_source(1) is True
    assert is_live_source("rtsp://1.2.3.4/stream") is True
    assert is_live_source("http://camera/live") is True
    assert is_live_source("/path/to/file.mp4") is False
    assert is_live_source("vid.mp4") is False


def test_live_reader_drops_oldest_under_back_pressure():
    """Simulate a slow consumer on a live feed — reader must drop, not block.

    We use a file source with ``live=True`` and a small queue. The
    background thread reads all frames quickly while the main thread
    sleeps; the queue must drop the oldest frames rather than block.
    """
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "tmp.mp4")
        _write_dummy_video(p, n_frames=80)

        r = ThreadedVideoReader(p, queue_size=2, live=True)
        # Wait long enough for the reader to consume the whole file. With
        # queue_size=2 and 80 source frames, ~78 must be dropped.
        time.sleep(0.8)

        # We should still be able to pull whatever's left in the queue.
        # Drain the iterator (it stops once the reader finished + queued
        # the sentinel after EOF).
        got = 0
        try:
            while True:
                _ = next(iter(r))
                got += 1
                if got > 5:
                    break
        except StopIteration:
            pass
        r.close()
        assert r.n_dropped >= 60, f"expected lots of drops, got {r.n_dropped}"


def test_threaded_writer_writes_all_frames():
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "out.mp4")
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        w = cv2.VideoWriter(out, fourcc, 30.0, (320, 240))
        if not w.isOpened():
            pytest.skip("no usable codec on this system")
        tw = ThreadedVideoWriter(w, queue_size=4)
        for i in range(20):
            f = np.zeros((240, 320, 3), dtype=np.uint8)
            cv2.putText(f, str(i), (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            tw.write(f)
        tw.close()

        # Read back and verify count
        cap = cv2.VideoCapture(out)
        n = 0
        while True:
            ok, _ = cap.read()
            if not ok:
                break
            n += 1
        cap.release()
        assert n == 20
