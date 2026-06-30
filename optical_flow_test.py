import cv2
import numpy as np
import os
import imutils

def update_threshold(val):
    global mag_threshold
    mag_threshold = val / 10.0

def update_angle(val):
    global angle_filter
    angle_filter = val

def update_tolerance(val):
    global angle_tolerance
    angle_tolerance = val

# Capture video from file
sourceFolder = '/home/eliran/Desktop/anomalyResults/testVideos/Sea/'
sourcePath = os.path.join(sourceFolder, 'concatenated_video_22_5_780_to_790.mp4')

cap = cv2.VideoCapture(sourcePath)

width = 640

# Read the first frame
ret, first_frame = cap.read()
if not ret:
    print("Error: Unable to read the video file.")
    cap.release()
    cv2.destroyAllWindows()
    exit()

first_frame = imutils.resize(first_frame, width)

# Get the frame dimensions
height, width = first_frame.shape[:2]

# Define the codec and create VideoWriter object
output_path = os.path.join(sourceFolder, 'output_video.mp4')
fourcc = cv2.VideoWriter_fourcc(*'avc1')
out = cv2.VideoWriter(output_path, fourcc, 20.0, (2 * width, height))  # Width is original width

# Convert the first frame to grayscale and upload to GPU
prev_gray_gpu = cv2.cuda_GpuMat()
prev_gray_gpu.upload(cv2.cvtColor(first_frame, cv2.COLOR_BGR2GRAY))

# Create GPU optical flow instance
optical_flow = cv2.cuda_FarnebackOpticalFlow.create(
    numLevels=3, pyrScale=0.5, fastPyramids=False, winSize=15, numIters=3, polyN=5, polySigma=1.2, flags=0
)

# Create a window
cv2.namedWindow('Source and Optical Flow')

# Create trackbars
mag_threshold = 100  # Initial threshold (2.0 when divided by 10)
angle_filter = 260  # Initial angle to filter (degrees)
angle_tolerance = 10  # Initial angle tolerance (degrees)

cv2.createTrackbar('Threshold', 'Source and Optical Flow', mag_threshold, 500, update_threshold)
cv2.createTrackbar('Angle', 'Source and Optical Flow', angle_filter, 360, update_angle)
cv2.createTrackbar('Tolerance', 'Source and Optical Flow', angle_tolerance, 180, update_tolerance)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = imutils.resize(frame, width)

    # Convert the current frame to grayscale and upload to GPU
    gray_gpu = cv2.cuda_GpuMat()
    gray_gpu.upload(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))

    # Calculate optical flow
    flow_gpu = optical_flow.calc(prev_gray_gpu, gray_gpu, None)

    # Download flow from GPU to CPU
    flow = flow_gpu.download()

    # Compute the magnitude and angle of the flow
    magnitude, angle = cv2.cartToPolar(flow[..., 0], flow[..., 1])

    # Adjust angle calculation
    angle_degrees = (angle * 180 / np.pi) + 90  # Convert radians to degrees and adjust
    angle_degrees = np.where(angle_degrees >= 360, angle_degrees - 360, angle_degrees)

    # Threshold the magnitude to get the foreground mask
    mag_threshold_val = mag_threshold / 10.0
    foreground_mask = (magnitude > mag_threshold_val).astype(np.uint8) * 255

    # Filter based on angle
    angle_min = (angle_filter - angle_tolerance) % 360
    angle_max = (angle_filter + angle_tolerance) % 360

    if angle_min < angle_max:
        angle_mask = ((angle_degrees < angle_min) | (angle_degrees > angle_max)).astype(np.uint8) * 255
    else:
        angle_mask = ((angle_degrees < angle_min) & (angle_degrees > angle_max)).astype(np.uint8) * 255

    # Combine magnitude and angle masks
    combined_mask = cv2.bitwise_and(foreground_mask, angle_mask)

    # Apply erosion and dilation to the combined mask
    # combined_mask = cv2.erode(combined_mask, np.ones((3, 3), np.uint8), iterations=1)
    # combined_mask = cv2.dilate(combined_mask, np.ones((21, 21), np.uint8), iterations=2)

    combined_mask = cv2.cvtColor(combined_mask, cv2.COLOR_GRAY2BGR)

    # Create an HSV image with the same size as the frame
    hsv = np.zeros_like(frame)
    hsv[..., 1] = 255  # Set saturation to maximum

    # Normalize magnitude to the range [0, 255]
    mag_norm = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX)

    # Set the hue according to the flow direction
    hsv[..., 0] = (angle_degrees + 90) % 360 / 2  # Adjust the hue calculation to match the angle adjustment
    hsv[..., 2] = mag_norm  # Set value according to normalized magnitude

    # Convert HSV to BGR
    bgr_flow = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    # Define the alpha for blending
    alpha = 0.5  # You can adjust the alpha value as needed

    # Overlay the BGR flow on the original frame
    overlay_frame = cv2.addWeighted(frame, 1 - alpha, bgr_flow, alpha, 0)

    combined_frame = np.hstack((overlay_frame, combined_mask))

    # Write the frame to the video file
    out.write(combined_frame)

    # Display the result
    cv2.imshow('Source and Optical Flow', combined_frame)

    if cv2.waitKey(1) & 0xFF == 27:  # Press 'Esc' key to exit
        break

    # Update the previous frame
    prev_gray_gpu = gray_gpu

cap.release()
out.release()
cv2.destroyAllWindows()
