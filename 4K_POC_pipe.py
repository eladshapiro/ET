import cv2
import time
import numpy as np
import sys
import threading
import queue

from ocsort_org import OCSort

video_path = "/home/eliran/Desktop/anomalyResults/testVideos/Elsec_scene/4K_sample.MOV"

cap = cv2.VideoCapture(video_path)
if not cap.isOpened():
    print("Error opening video file.")
    sys.exit(1)

ret, frame = cap.read()
if not ret:
    print("Can't get frame")
    sys.exit(1)

sz = frame.shape
sz2 = (sz[0], sz[1], 1)

npMat1 = np.random.randint(0, 255, size=sz).astype(np.uint8)
cuMat = cv2.cuda_GpuMat(npMat1)

npMat2 = np.random.randint(0, 255, size=sz2).astype(np.uint8)
cuMatFg = cv2.cuda_GpuMat(npMat2)

stream = cv2.cuda_Stream()

bg_subtractor = cv2.cuda.createBackgroundSubtractorMOG2(history=500, detectShadows=False)
minVar = 25 ** 2
bg_subtractor.setVarMax(minVar)
bg_subtractor.setVarMin(minVar)

q_morph = queue.Queue(maxsize=1)
q_track = queue.Queue(maxsize=1)

SENTINEL = None
stop_event = threading.Event()


def morph_worker(q_in, q_out):
    while not stop_event.is_set():
        try:
            item = q_in.get(timeout=0.5)
        except queue.Empty:
            continue
        if item is SENTINEL:
            q_out.put(SENTINEL)
            break
        frame, fgmask, mog2_time, read_time = item

        start = time.time()
        if fgmask is None or fgmask.size == 0:
            proc_mask = fgmask
            morph_time = 0.0
        else:
            proc_mask = cv2.erode(fgmask, np.ones((3, 3), np.uint8))
            proc_mask = cv2.dilate(proc_mask, np.ones((21, 21), np.uint8))
            morph_time = (time.time() - start) * 1000.0

        # Retry until the frame is put successfully or stopped
        while not stop_event.is_set():
            try:
                q_out.put((frame, proc_mask, mog2_time, morph_time, read_time), timeout=0.5)
                break
            except queue.Full:
                continue


def tracking_worker(q_in):
    tracker = OCSort(det_thresh=0.5, max_age=30, min_hits=3, iou_threshold=0.3, delta_t=3)
    prev_disp_time = time.time()
    frame_times = []

    while not stop_event.is_set():
        try:
            item = q_in.get(timeout=0.5)
        except queue.Empty:
            continue
        if item is SENTINEL:
            break
        frame, proc_mask, mog2_time, morph_time, read_time = item

        numLabels, labels, stats, centroids = cv2.connectedComponentsWithStats(proc_mask, 8, cv2.CV_32S)
        detections = []
        for i in range(1, numLabels):
            x, y, w, h, area = stats[i]
            detections.append([x, y, x + w, y + h, 1.0])
        detections = np.array(detections) if detections else np.empty((0, 5))

        start_update = time.time()
        tracks = tracker.update(detections, (frame.shape[0], frame.shape[1]), (frame.shape[0], frame.shape[1]))
        update_time = (time.time() - start_update) * 1000.0

        for track in tracks:
            x1, y1, x2, y2, track_id = track.astype(int)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"ID: {track_id}", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

        # Instantaneous FPS
        curr_disp_time = time.time()
        fps = 1.0 / (curr_disp_time - prev_disp_time) if (curr_disp_time - prev_disp_time) > 0 else 0
        prev_disp_time = curr_disp_time

        # Average FPS over the last 1 second
        frame_times.append(curr_disp_time)
        frame_times = [t for t in frame_times if t > curr_disp_time - 1.0]
        avg_fps = len(frame_times)

        new_width = 640
        new_height = int(frame.shape[0] * (new_width / frame.shape[1]))
        resized_frame = cv2.resize(frame, (new_width, new_height))
        resized_mask = cv2.resize(proc_mask, (new_width, new_height))

        cv2.putText(resized_frame, f"FPS: {fps:.1f} (avg: {avg_fps:.1f})", (10, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        cv2.putText(resized_frame, f"MOG2: {mog2_time:.1f} ms", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        cv2.putText(resized_frame, f"Morph: {morph_time:.1f} ms", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        cv2.putText(resized_frame, f"Tracking: {update_time:.1f} ms (active: {len(tracks)})", (10, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        cv2.putText(resized_frame, f"Comp: {mog2_time + morph_time + update_time:.1f} ms", (10, 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        cv2.imshow("Frame", resized_frame)
        cv2.imshow("FG Mask", resized_mask)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            stop_event.set()
            break


# Start threads
t_morph = threading.Thread(target=morph_worker, args=(q_morph, q_track))
t_track = threading.Thread(target=tracking_worker, args=(q_track,))
t_morph.start()
t_track.start()

# Main loop
while not stop_event.is_set():
    ret, frame = cap.read()
    if not ret:
        break

    start = time.time()
    cuMat.upload(frame)
    bg_subtractor.apply(cuMat, -1, stream, cuMatFg)
    stream.waitForCompletion()
    fgmask = cuMatFg.download()
    mog2_time = (time.time() - start) * 1000.0

    # Retry until successful or stop_event is set
    while not stop_event.is_set():
        try:
            q_morph.put((frame, fgmask, mog2_time, time.time()), timeout=0.5)
            break
        except queue.Full:
            continue

# Clean up
stop_event.set()
try:
    q_morph.put(SENTINEL, timeout=0.5)
except queue.Full:
    pass
try:
    q_track.put(SENTINEL, timeout=0.5)
except queue.Full:
    pass

t_morph.join()
t_track.join()
cap.release()
cv2.destroyAllWindows()
