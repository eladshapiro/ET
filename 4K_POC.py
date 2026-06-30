import cv2
import time
import numpy as np
import sys

# Import OCSort from your module
from ocsort_org import OCSort

# Path to the 4K video file
video_path = "/home/eliran/Desktop/anomalyResults/testVideos/Elsec_scene/4K_sample.MOV"
# video_path = "/home/eliran/Desktop/anomalyResults/testVideos/Elsec_scene/setup_2.avi"

# Open the video file
cap = cv2.VideoCapture(video_path)
if not cap.isOpened():
    print("Error opening video file.")
    exit(1)

ret, frame = cap.read()
if not ret:
    print("Can't get frame")
    sys.exit()

# Initialize GPU mats and background subtractor
sz = frame.shape
sz2 = (sz[0], sz[1], 1)

npMat1 = np.random.randint(0, 255, size=sz).astype(np.uint8)
cuMat = cv2.cuda_GpuMat(npMat1)

npMat2 = np.random.randint(0, 255, size=sz2).astype(np.uint8)
cuMatFg = cv2.cuda_GpuMat(npMat2)

bg_subtractor = cv2.cuda.createBackgroundSubtractorMOG2(history=500, detectShadows=False)
minVar = 25 ** 2
bg_subtractor.setVarMax(minVar)
bg_subtractor.setVarMin(minVar)

# For FPS calculation
prev_time = time.time()

# Initialize OCSort tracker instance with desired parameters
tracker = OCSort(det_thresh=0.5, max_age=30, min_hits=3, iou_threshold=0.3, delta_t=3)

while True:
    ret, frame = cap.read()
    if not ret:
        break  # End of video

    # Measure MOG2 time separately
    start_mog2 = time.time()
    cuMat.upload(frame)
    stream = cv2.cuda_Stream()
    bg_subtractor.apply(cuMat, -1, stream, cuMatFg)
    stream.waitForCompletion()
    fgmask = cuMatFg.download()
    mog2_time = (time.time() - start_mog2) * 1000.0  # in milliseconds

    # Measure morphological processing time separately
    start_morph = time.time()
    fgmask = cv2.erode(fgmask, np.ones((3, 3), np.uint8))
    fgmask = cv2.dilate(fgmask, np.ones((21, 21), np.uint8))
    morph_time = (time.time() - start_morph) * 1000.0  # in milliseconds

    # Get connected components (first label is background)
    numLabels, labels, stats, centroids = cv2.connectedComponentsWithStats(fgmask, 8, cv2.CV_32S)
    detections = []
    for i in range(1, numLabels):
        x, y, w, h, area = stats[i]
        # Optionally filter out very small regions
        # if area < 500:
        #     continue
        # Create detection in the format [x1, y1, x2, y2, score]
        x1, y1 = x, y
        x2, y2 = x + w, y + h
        score = 1.0  # fixed score as detections come from background subtraction
        detections.append([x1, y1, x2, y2, score])
    if len(detections) > 0:
        detections = np.array(detections)
    else:
        detections = np.empty((0, 5))

    # Time the tracker update function
    start_update = time.time()
    # Update tracker using the update function (not update_public)
    # Here, we pass (frame height, frame width) as both img_info and img_size.
    tracks = tracker.update(detections, (frame.shape[0], frame.shape[1]), (frame.shape[0], frame.shape[1]))
    update_time = (time.time() - start_update) * 1000.0  # in milliseconds

    # Draw bounding boxes and object IDs
    for track in tracks:
        # Each track is in the format [x1, y1, x2, y2, object_id]
        x1, y1, x2, y2, track_id = track.astype(int)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, f"ID: {track_id}", (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    # Calculate FPS
    curr_time = time.time()
    fps = 1.0 / (curr_time - prev_time) if (curr_time - prev_time) > 0 else 0
    prev_time = curr_time

    # Resize both the frame and the foreground mask to a width of 640 (maintaining aspect ratio)
    height, width = frame.shape[:2]
    new_width = 640
    new_height = int(height * (new_width / width))
    resized_frame = cv2.resize(frame, (new_width, new_height))
    resized_fgmask = cv2.resize(fgmask, (new_width, new_height))

    # Overlay FPS, object count and tracker update time on one line...
    object_count = tracks.shape[0] if tracks.size > 0 else 0
    cv2.putText(resized_frame, f"FPS: {fps:.1f}", (10, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    cv2.putText(resized_frame, f"Objects: {object_count} ({update_time:.1f} ms)", (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    # ...and display the MOG2 and morphological processing times on separate lines.
    cv2.putText(resized_frame, f"MOG2: {mog2_time:.1f} ms", (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    cv2.putText(resized_frame, f"Morph: {morph_time:.1f} ms", (10, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    # Display the resulting frames
    cv2.imshow("Frame", resized_frame)
    cv2.imshow("FG Mask", resized_fgmask)

    # Exit if 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Clean up
cap.release()
cv2.destroyAllWindows()
