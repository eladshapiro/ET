import os
from threading import Thread
import cv2
import time
from queue import Queue

from utils import resize_image

import numpy as np
from datetime import datetime
from collections import deque


# File-path → measured fps. Shared across VideoStream instances and call
# sites: __init__ measures once per file; the playlist-advance path in
# update() and the resume-time scan in _find_playlist_position then read it
# back instead of re-measuring (which would otherwise burn 30 frame reads
# per playlist file traversed).
_PTS_FPS_CACHE: "dict[str, float]" = {}


def _measure_capture_fps_from_pts(cap, n_samples: int = 30):
    """Return the file's true fps from pts stride, or None on failure.

    Reads up to `n_samples` frames from frame 0, collects the inter-frame
    delta from `CAP_PROP_POS_MSEC`, and returns 1 / median(delta). Always
    rewinds to frame 0 before returning. Robust against bogus
    `CAP_PROP_FPS` metadata (re-encoded files, MJPEG containers tagged
    600 fps, VFR sources)."""
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    deltas = []
    last = cap.get(cv2.CAP_PROP_POS_MSEC)
    for _ in range(n_samples):
        ok, _frame = cap.read()
        if not ok:
            break
        cur = cap.get(cv2.CAP_PROP_POS_MSEC)
        if cur > last:
            deltas.append((cur - last) / 1000.0)
        last = cur
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    if not deltas:
        return None
    median_dt = float(np.median(deltas))
    if median_dt <= 0:
        return None
    return 1.0 / median_dt


def _get_capture_fps(cap, video_path: "str | None" = None) -> float:
    """Return a usable fps for `cap`. Prefers cached pts measurement,
    falls back to a fresh pts measurement, then to container metadata,
    then to 25.0. Caches successful pts measurements by `video_path`."""
    if video_path is not None and video_path in _PTS_FPS_CACHE:
        return _PTS_FPS_CACHE[video_path]
    measured = _measure_capture_fps_from_pts(cap)
    if measured is not None:
        if video_path is not None:
            _PTS_FPS_CACHE[video_path] = measured
        return measured
    return cap.get(cv2.CAP_PROP_FPS) or 25.0


class VideoStream(object):
    def __init__(self, videoSource, rescale_width, resultsDir, cropMargins, capture_gst_pipeline, average_frames,
                 sensorID, stop_at_end_of_video_file, video_file_realtime_playback,
                 resume_time=None, video_start_time=None,
                 resume_playlist_idx=None, resume_playlist_time_offset=None,
                 start_sec_skip=0.0):
        self.stop_at_end_of_video_file = stop_at_end_of_video_file
        self.video_file_realtime_playback = video_file_realtime_playback

        self.alpha = None
        self.ema_resized = None
        self.use_ema = False
        self.configure_ema(average_frames)  # do setup here

        max_queue_size = 100  # no limit on the queue size
        self.frame_queue = Queue(maxsize=max_queue_size)

        self.cropMargins = cropMargins

        # self.frame = None
        # self.full_frame = None
        self.stopThread = False
        self.rescale_width = rescale_width

        self.is_file_source = False
        self.is_webcam = False

        self.endOfFile = False

        self.hold_update = True

        self._time_origin = 0.0

        # Support list of files: play sequentially like one big file
        self._file_playlist = []
        self._file_playlist_idx = 0
        self._playlist_time_offset = 0.0  # cumulative seconds from previous files
        self._last_good_relative_time = 0.0  # last relative time (without _time_origin) from a successful read
        if isinstance(videoSource, list):
            self._file_playlist = list(videoSource)
            videoSource = self._file_playlist[0]
            self.is_file_source = True
        elif isinstance(videoSource, str) and videoSource.endswith(('.avi', '.mp4', '.mov', 'MOV', '.mkv')):
            self.is_file_source = True
            videoSource = os.path.abspath(os.path.join(resultsDir, '..', '..', 'testVideos', videoSource))
        elif isinstance(videoSource, int):
            self.is_webcam = True

        # Epoch offset: convert relative video seconds to absolute timestamps.
        # Only meaningful for file sources — RTSP/webcam already provide wall-clock time.
        if video_start_time and self.is_file_source:
            try:
                for fmt in ("%d/%m/%Y %H:%M:%S", "%d/%m/%Y %H:%M"):
                    try:
                        dt = datetime.strptime(video_start_time, fmt)
                        break
                    except ValueError:
                        continue
                else:
                    raise ValueError("no format matched")
                self._time_origin = dt.timestamp()
                print(f'[sensor {sensorID}] Video start time set to {dt}')
            except ValueError:
                print(f'[sensor {sensorID}] WARNING: could not parse video_start_time "{video_start_time}", '
                      f'expected format "dd/mm/yyyy HH:MM[:SS]". Using relative time.')

        # Resume from a previous position (continue mode)
        pos_in_file_ms = None
        if resume_time is not None and self.is_file_source:
            seek_sec = resume_time - self._time_origin
            if seek_sec > 0:
                if self._file_playlist:
                    start_idx = resume_playlist_idx if resume_playlist_idx is not None else 0
                    start_offset = resume_playlist_time_offset if resume_playlist_time_offset is not None else 0.0
                    if start_idx == 0 and len(self._file_playlist) > 1:
                        print(f'[sensor {sensorID}] Scanning {len(self._file_playlist)} video files '
                              f'to find resume point ({seek_sec:.0f}s)...')
                    idx, cumulative = self._find_playlist_position(seek_sec, start_idx, start_offset)
                    self._file_playlist_idx = idx
                    self._playlist_time_offset = cumulative
                    videoSource = self._file_playlist[idx]
                    pos_in_file_ms = (seek_sec - cumulative) * 1000.0
                    print(f'[sensor {sensorID}] Resuming from file {idx + 1}/{len(self._file_playlist)} '
                          f'({os.path.basename(videoSource)}) at {seek_sec - cumulative:.1f}s')
                else:
                    pos_in_file_ms = seek_sec * 1000.0
                    print(f'[sensor {sensorID}] Resuming single file at {seek_sec:.1f}s')

        self.videoSource = videoSource

        if self.is_webcam:

            self.capture = cv2.VideoCapture(videoSource)
            self.outFPS = int(self.capture.get(cv2.CAP_PROP_FPS))
            calibrate_fps = False

            # self.capture = cv2.VideoCapture(videoSource, cv2.CAP_V4L2)
            # self.capture.set(cv2.CAP_PROP_FPS, 30.0)
            # codec = 0x47504A4D  # MJPG
            # self.capture.set(cv2.CAP_PROP_FOURCC, codec)
            # self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            # self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        else:

            if self.is_file_source:

                self.capture = cv2.VideoCapture(videoSource)

                # Trust pts stride over CAP_PROP_FPS metadata: containers
                # routinely lie (e.g. an MJPEG .avi tagged 600 fps), and that
                # bogus number then poisons every fps-derived constant in the
                # pipeline plus the synopsis (whose mapping develops periodic
                # gaps → flicker when timestamp deltas don't divide cleanly
                # by the reported fps). Measure before applying user seeks
                # since the helper rewinds to frame 0.
                reported_fps = float(self.capture.get(cv2.CAP_PROP_FPS) or 0.0)
                measured_fps = _measure_capture_fps_from_pts(self.capture)
                self.outFPS = int(round(measured_fps)) if measured_fps else int(reported_fps)
                origin = (f"measured {measured_fps:.2f}" if measured_fps
                          else "measurement failed")
                print(f"[sensor {sensorID}] FPS: {self.outFPS} "
                      f"({origin}; container reported {reported_fps:.2f})")
                if measured_fps is not None:
                    _PTS_FPS_CACHE[videoSource] = measured_fps

                # Seek to resume position within the current file
                if pos_in_file_ms is not None and pos_in_file_ms > 0:
                    self.capture.set(cv2.CAP_PROP_POS_MSEC, pos_in_file_ms)

                # Manual fast-forward: skip the first N seconds. Independent of the
                # resume mechanism — useful when iterating on a long file and you
                # want to jump straight to the interesting part.
                if start_sec_skip and start_sec_skip > 0 and pos_in_file_ms is None:
                    self.capture.set(cv2.CAP_PROP_POS_MSEC, float(start_sec_skip) * 1000.0)
                    print(f'[sensor {sensorID}] start_sec_skip: seeking to {start_sec_skip:.1f}s')

                calibrate_fps = False

            else:

                if capture_gst_pipeline:
                    cv2.setLogLevel(2)  # ERROR level, suppresses warnings
                    gst_pipeline = (
                        f'rtspsrc location="{videoSource}" protocols=tcp latency=200 '
                        'do-rtsp-keep-alive=true drop-on-latency=true ! '
                        'rtph264depay ! h264parse ! avdec_h264 ! '
                        'videoconvert ! video/x-raw,format=BGR ! '
                        'appsink drop=true sync=false max-buffers=2'
                    )

                    self.capture = cv2.VideoCapture(gst_pipeline, cv2.CAP_GSTREAMER)
                    if not self.capture.isOpened():
                        raise RuntimeError("Failed to open RTSP via GStreamer")

                    # warm-up: wait for a real frame
                    for _ in range(50):
                        ok, frame = self.capture.read()
                        if ok and frame is not None:
                            break
                    else:
                        raise RuntimeError("No frames received from RTSP (timeout)")

                else:

                    self.capture = cv2.VideoCapture(videoSource)

                calibrate_fps = True

        if calibrate_fps:  # calibrate fps
            # Measure actual FPS
            print("Measuring FPS...")
            frame_count = 0
            fps_start_time = time.time()

            while time.time() - fps_start_time < 5.0:  # Measure for few seconds
                ret, _ = self.capture.read()
                if not ret:
                    break
                frame_count += 1

            elapsed_time = time.time() - fps_start_time
            self.outFPS = round(frame_count / elapsed_time if elapsed_time > 0 else 25)  # Fallback if zero

            print(f"[sensor {sensorID}] RTSP Estimated FPS: {self.outFPS}")

        timeout = 5  # Set a timeout of 10 seconds
        start_time = time.time()
        while not self.capture.isOpened():
            time.sleep(0.01)
            if time.time() - start_time > timeout:
                print("Error: Video capture couldn't be opened within the timeout period.")
                break

        _, frame = self.capture.read()

        # If seek landed past end of file, advance through playlist
        while frame is None and self._file_playlist and self._file_playlist_idx < len(self._file_playlist) - 1:
            # Add current file's duration to offset before advancing
            fps = _get_capture_fps(self.capture, self.videoSource)
            n_frames = self.capture.get(cv2.CAP_PROP_FRAME_COUNT)
            self._playlist_time_offset += n_frames / fps if fps > 0 else 0.0
            self._file_playlist_idx += 1
            _next = self._file_playlist[self._file_playlist_idx]
            print(f'[VideoStream] Seek overshoot, advancing to {os.path.basename(_next)} '
                  f'({self._file_playlist_idx + 1}/{len(self._file_playlist)})')
            self.capture.release()
            self.capture = cv2.VideoCapture(_next)
            self.videoSource = _next
            _, frame = self.capture.read()

        frame = self.cropFrame(frame)

        self.raw_height, self.raw_width = frame.shape[:2]

        if self.rescale_width is not None:
            h, w = frame.shape[:2]
            self.rescale_height = int(h * self.rescale_width / w)

            frame = resize_image(frame, self.rescale_width, self.rescale_height)

        self.width = int(frame.shape[1])
        self.height = int(frame.shape[0])
        self.frame_shape = frame.shape

        image_float = frame.astype(np.float32)
        std_deviation_per_pixel = np.std(image_float, axis=-1)
        median_std_deviation = np.median(std_deviation_per_pixel)
        self.mog2_detect_shadows = False
        # if median_std_deviation > 3:
        #     self.mog2_detect_shadows = True
        #     print(f'[sensor {sensorID}] Detected VIS image. Setting MOG2 to detect shadows and remove them.')
        # else:
        #     self.mog2_detect_shadows = False
        #     print(f'[sensor {sensorID}] Detected thermal image. Setting MOG2 to merge shadows with foreground objects.')

        # Start the thread to read frames from the video stream
        self.thread = Thread(target=self.update, args=())
        self.thread.daemon = True
        self.thread.start()

    def configure_ema(self, average_frames: float | int) -> None:
        """
        Configure exponential moving average (EMA) smoothing.
        - average_frames > 0 enables EMA with alpha = 2/(N+1)
        - average_frames <= 0 disables EMA and forces reset
        """
        if average_frames and average_frames > 0:
            N = int(average_frames)
            self.alpha = 2.0 / (N + 1.0)
            self.use_ema = True
            # only reset accumulator if changing N
            if self.ema_resized is not None and self.ema_resized.shape[0] == 0:
                self.ema_resized = None
        else:
            # force disable + reset
            self.use_ema = False
            self.alpha = None
            self.ema_resized = None

    def _find_playlist_position(self, seek_sec, start_idx=0, start_offset=0.0):
        """Scan playlist from start_idx to find the file containing seek_sec.
        Returns (file_index, cumulative_time_before_that_file)."""
        cumulative = start_offset
        for idx in range(start_idx, len(self._file_playlist)):
            path = self._file_playlist[idx]
            cap = cv2.VideoCapture(path)
            fps = _get_capture_fps(cap, path)
            n_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
            duration = n_frames / fps if fps > 0 else 0.0
            cap.release()
            if cumulative + duration > seek_sec:
                return idx, cumulative
            cumulative += duration
        # Past end of playlist — clamp to last file
        return len(self._file_playlist) - 1, cumulative - duration

    def cropFrame(self, frame):
        if self.cropMargins is not None:
            croppedFrame = frame[self.cropMargins[0]:frame.shape[0] - self.cropMargins[1],
                           self.cropMargins[2]:frame.shape[1] - self.cropMargins[3]]
        else:
            croppedFrame = frame

        return croppedFrame

    def update(self):
        # Read the next frame from the stream in a different thread
        frame_interval = 1.0 / self.outFPS
        while not self.stopThread:
            start_time = time.time()
            if self.capture.isOpened():

                if self.is_file_source:
                    (self.status, tempFrame) = self.capture.read()
                    relative_time = self._playlist_time_offset + self.capture.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
                    frame_time = self._time_origin + relative_time
                    if self.status:
                        self._last_good_relative_time = relative_time
                    if not self.status:  # reached end of file
                        # Accumulate offset from last successful relative time
                        self._playlist_time_offset = self._last_good_relative_time
                        # Try advancing to next file in playlist
                        if self._file_playlist and self._file_playlist_idx < len(self._file_playlist) - 1:
                            self._file_playlist_idx += 1
                            _next = self._file_playlist[self._file_playlist_idx]
                            print(f'[VideoStream] Advancing to next file: {os.path.basename(_next)} '
                                  f'({self._file_playlist_idx + 1}/{len(self._file_playlist)})')
                            self.capture.release()
                            self.capture = cv2.VideoCapture(_next)
                            self.videoSource = _next
                            continue
                        if self.stop_at_end_of_video_file:
                            self.endOfFile = True
                            self.stopThread = True
                            self.frame_queue.put((None, None, None))
                            break
                        else:
                            self.capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                            print(f'Rewind video file to start ({datetime.now()})')
                            continue  # Restart the loop cleanly with the new frame
                else:
                    (self.status, tempFrame) = self.capture.read()
                    frame_time = time.time()

                if tempFrame is not None:
                    croppedFrame = self.cropFrame(tempFrame)
                    if len(tempFrame.shape) == 2:
                        frame_3channels = cv2.cvtColor(croppedFrame, cv2.COLOR_GRAY2BGR)
                    else:
                        frame_3channels = croppedFrame

                    full_frame = frame_3channels
                    if self.rescale_width is not None:
                        resized_frame = resize_image(frame_3channels, self.rescale_width, self.rescale_height)
                    else:
                        resized_frame = frame_3channels

                    if self.use_ema:
                        r = resized_frame.astype(np.float32)
                        if self.ema_resized is None:
                            self.ema_resized = r.copy()
                        else:
                            cv2.accumulateWeighted(r, self.ema_resized, self.alpha)
                        ema_frame = np.clip(self.ema_resized, 0, 255).astype(np.uint8)
                        self.frame_queue.put((ema_frame, full_frame, frame_time))
                    else:
                        self.frame_queue.put((resized_frame, full_frame, frame_time))

                else:
                    self.capture.release()
                    self.capture = cv2.VideoCapture(self.videoSource)
                    print('Recover for stream freeze')

                queue_size = self.frame_queue.qsize()
                if self.is_file_source:
                    if self.video_file_realtime_playback or queue_size >= 5:
                        # Throttle frame grabbing
                        elapsed = time.time() - start_time
                        time_to_wait = frame_interval - elapsed
                        if time_to_wait > 0:
                            time.sleep(time_to_wait)

            else:
                while not self.capture.isOpened():
                    print("Capture is not open")
                    self.capture.release()
                    time.sleep(0.1)
                    self.capture = cv2.VideoCapture(self.videoSource)
                    time.sleep(0.5)
