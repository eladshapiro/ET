import time

import cv2
from ultralytics import YOLO
from ultralytics import YOLOWorld

import imutils

# Load the YOLO model
# model = YOLO("yolo8m_640/weights/best.pt")
# model = YOLO("yolo_8m_day_KITTI/weights/best.pt")

# Load a COCO-pretrained YOLO11n model
model = YOLO("COCO_person_car_100epochs/weights/best.pt")

# YOLO world
# model = YOLOWorld("yolov8m-worldv2.pt")
# model.set_classes(["person", "boat"])


class_names = model.names

# Open the video file
# video_path = "rtsp://10.199.240.211:8554/rtsp/1"
video_path = '/home/eliran/Desktop/anomalyResults/testVideos/VMD_YOLO_merging/walking_man_long.mp4'
# video_path = '/home/eliran/Desktop/anomalyResults/testVideos/for_yolo_testing/rawVideo_Sensor_0_part_1.avi'
# video_path = '/home/eliran/Desktop/anomalyResults/testVideos/AION/scene_1/day_test.mp4'
# video_path = '/home/eliran/Desktop/anomalyResults/testVideos/ELOP_gan_01.mp4'
# video_path = '/home/eliran/Downloads/solan_sample.mxg'
# video_path = '/home/eliran/Desktop/anomalyResults/testVideos/Sea/concatenated_video_20_5_910_to_920.mp4'

cap = cv2.VideoCapture(video_path)
width = 640

success, frame = cap.read()
frame = imutils.resize(frame, width=width)
width = frame.shape[1]
height = frame.shape[0]

# Define the codec and create VideoWriter object to save the video
output_path = "yolo_test_output_video.mp4"  # Output file path
fourcc = cv2.VideoWriter_fourcc(*'avc1')
fps = int(cap.get(cv2.CAP_PROP_FPS))  # Get frames per second from the input video
out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

stream = True
# Try to create different thread for the inference or the video capture if stream=False and video is stuck
# https://docs.ultralytics.com/modes/predict/#thread-safe-inference

while cap.isOpened():

    if stream:

        # Loop through the video frames
        for result in model.predict(source=video_path, stream=True, conf=0.1):
            # Process results
            frame = result.orig_img
            annotated_frame = result.plot()

            out.write(annotated_frame)

            # Display the annotated frame (optional)
            cv2.imshow("YOLO Inference", annotated_frame)

            # Break the loop if 'q' is pressed
            if cv2.waitKey(1) & 0xFF == 27:
                break

        break

    else:

        # Read a frame from the video
        success, frame = cap.read()

        if success:
            frame = imutils.resize(frame, width=width)

            # Run YOLO inference on the frame
            start_time = time.perf_counter()
            results = model.predict(source=frame, verbose=False, conf=0.1)
            print(f"YOLO inference time: {(time.perf_counter() - start_time) * 1000:.1f} ms")

            # Extract boxes, confidences, and classes
            boxes = results[0].boxes.xyxy.cpu().numpy()  # Bounding box coordinates in xyxy format
            confidences = results[0].boxes.conf.cpu().numpy()  # Confidence scores
            classes = results[0].boxes.cls.cpu().numpy().astype(int)  # Class IDs

            for i, box in enumerate(boxes):
                x1, y1, x2, y2 = map(int, box)  # Get bounding box coordinates
                conf = confidences[i]  # Confidence score
                cls_id = classes[i]  # Class ID
                class_name = class_names[cls_id]  # Class name based on ID

                # Draw the bounding box
                color = (0, 255, 0)  # Green color for the box
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

                # Display the class label and confidence score above the box
                label = f"{class_name} {conf:.2f}"
                cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

            out.write(frame)

            # Display the annotated frame
            cv2.imshow("YOLO Inference", frame)

            # Break the loop if 'q' is pressed
            if cv2.waitKey(1) & 0xFF == 27:
                break
        else:
            # Break the loop if the end of the video is reached
            break

cap.release()
out.release()
cv2.destroyAllWindows()
