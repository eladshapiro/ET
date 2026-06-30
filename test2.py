import time
import cv2

from videostream import VideoStream

RTSP_URL = "rtsp://10.199.240.230/axis-media/media.amp?videocodec=h264"

def main():
    vs = VideoStream(
        videoSource=RTSP_URL,
        rescale_width=640,          # your module rescales by WIDTH
        resultsDir=".",              # not used for RTSP
        cropMargins=None,            # or (top,bottom,left,right)
        capture_gst_pipeline=True,   # use your GStreamer pipeline
        average_frames=0,            # disable EMA for viewing
        sensorID=0,
        stop_at_end_of_video_file=False,
        video_file_realtime_playback=False
    )

    last_t = time.time()
    fps_ema = None
    alpha = 0.15

    while True:
        # blocks until a frame is available
        frame, full_frame, frame_time = vs.frame_queue.get()

        if frame is None:
            break

        now = time.time()
        dt = now - last_t
        last_t = now
        fps = 1.0 / dt if dt > 0 else 0.0
        fps_ema = fps if fps_ema is None else (1 - alpha) * fps_ema + alpha * fps

        cv2.putText(frame, f"FPS: {fps_ema:.1f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

        cv2.putText(frame, f"Q: {vs.frame_queue.qsize()}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

        cv2.imshow("VideoStream viewer (ESC to quit)", frame)
        if (cv2.waitKey(1) & 0xFF) == 27:
            break

    vs.stopThread = True
    try:
        vs.capture.release()
    except Exception:
        pass
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
