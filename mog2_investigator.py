import os
import time

import cv2
import numpy as np
import imutils

# sourcePath = 'rtsp://10.199.240.226:8554/rtsp/1'
# sourcePath = '/home/eliran/Desktop/anomalyResults/testVideos/Sea/concatenated_video_22_5_775_to_793.mp4'
# sourcePath = '/home/eliran/Desktop/anomalyResults/testVideos/Rapid_contrast_change/day.mp4'
# sourcePath = '/home/eliran/Desktop/anomalyResults/testVideos/AION/scene_2/thermal_train.mp4'
# sourcePath = '/home/eliran/Desktop/anomalyResults/testVideos/AION/scene_1/thermal_train.mp4'
# sourcePath = '/home/eliran/Desktop/anomalyResults/testVideos/AION/scene_2/day_train.mp4'
# sourcePath = '/home/eliran/Desktop/anomalyResults/testVideos/AION/scene_1/day_train.mp4'

sourcePath = '/home/eliran/Desktop/anomalyResults/testVideos/VMD_YOLO_merging/walking_man_long.mp4'
# sourcePath = 'rtsp://10.199.240.211:8554/rtsp/1'

# sourcePath = '/home/eliran/Desktop/anomalyResults/testVideos/VMD_Testset_ELOP/Ein_Qiniyye_19_Core2_03001036_SDI_IN_2.avi'
# sourcePath = '/home/eliran/Desktop/anomalyResults/testVideos/VMD_Testset_ELOP/Ein_Qiniyye_21_Core2_03001036_SDI_IN.avi'
# sourcePath = '/home/eliran/Desktop/anomalyResults/testVideos/VMD_Testset_ELOP/Ein_Qiniyye_67_Core2_03001036_SDI_IN_1.avi'
# sourcePath = '/home/eliran/Desktop/anomalyResults/testVideos/VMD_Testset_ELOP/Ein_Qiniyye_24_Core2_03001036_SDI_IN_1.avi'
# filter_th = 0.8
# sourcePath = '/home/eliran/Desktop/anomalyResults/testVideos/VMD_Testset_ELOP/Ein_Qiniyye_21_Core2_03001036_SDI_IN_3_from_0_to_3250.avi'
# sourcePath = '/home/eliran/Downloads/MxFFS-Volume 1 of mx10-26-254-249_01.mxg'

# sourcePath = '/home/eliran/Desktop/anomalyResults/testVideos/road_with_field_10min.mp4'


init_mog_2_calib = True
min_pixel_std = 0

mode_step_and_stare = False
stare_time = 75
min_time_for_detections = 5
filter_th = 0

scale_down = True

max_history_frames = 200

# Split the source path into directory, file name, and extension
directory, filename = os.path.split(sourcePath)
name, extension = os.path.splitext(filename)
new_filename = f"{name}_processed{extension}"
processed_path = os.path.join(directory, new_filename)

# Create a VideoCapture object
cap = cv2.VideoCapture(sourcePath)  # Replace with your video file

historyLength = max_history_frames
blur_kernel = 0
std_multiplier = 4

erode_kernel = 3
dilate_kernel = 21

varThreshold = std_multiplier ** 2
minVar = min_pixel_std ** 2

frame_wait = 1  # [msec]
play_video = True

# Get video properties
fps = int(cap.get(cv2.CAP_PROP_FPS))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))  # Codec

if scale_down:
    max_width = 1600
    if (2 * width) > max_width:
        width = int(max_width / 2)

frame_number = 0

total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

calibrate_mog2_thresholds = False
stable_mog_2_thresholds = False

ret, frame = cap.read()
frame = imutils.resize(frame, width)

# Get video properties
frame_width, frame_height = frame.shape[1], frame.shape[0]

if sourcePath.startswith('rtsp'):
    save_video = False
else:
    save_video = True

if save_video:
    # Define the VideoWriter
    out = cv2.VideoWriter(
        processed_path, fourcc, fps, (frame_width, frame_height)
    )


def on_change(value):
    global next_frame, play_video
    next_frame = True
    # print('Tracker move')


def mouseWheel_callback(event, x, y, flags, param):
    global frame_number

    step = 50

    if event == cv2.EVENT_MOUSEWHEEL:
        if flags < 0:
            new_pos = frame_number + step
        else:
            new_pos = frame_number - step

        cv2.setTrackbarPos('Seek', 'Background Subtraction', new_pos)


cv2.namedWindow("Morphology")
cv2.createTrackbar('Erode', 'Morphology', erode_kernel, 30, on_change)
cv2.createTrackbar('Dilate', 'Morphology', dilate_kernel, 30, on_change)

cv2.namedWindow("Background Subtraction")
# cv2.createTrackbar('Frame Delay', 'Background Subtraction', frame_waitkey, 100, on_change)
if total_frames > 0:
    cv2.createTrackbar('Seek', 'Background Subtraction', 0, total_frames, on_change)
cv2.createTrackbar('History Length', 'Background Subtraction', historyLength, 2000, on_change)
cv2.createTrackbar('Background pixels min std', 'Background Subtraction', min_pixel_std, 50, on_change)
cv2.createTrackbar('Foreground th. std multiplier', 'Background Subtraction', std_multiplier, 10, on_change)
cv2.createTrackbar('Blur', 'Background Subtraction', blur_kernel, 100, on_change)

cv2.setMouseCallback("Background Subtraction", mouseWheel_callback)

# Initialize MOG2 background subtractor
bg_subtractor = cv2.createBackgroundSubtractorMOG2(history=historyLength, varThreshold=varThreshold,
                                                   detectShadows=False)
bg_subtractor.setVarMin(minVar)

t = []
historyCounter = 0

num_isolated_pixels = []

# Parameters
history_length = 5  # Number of frames to track for trend analysis
improvement_threshold = 1  # Minimum change to consider as improvement
std_threshold = 5
initial_min_pixel_std = cv2.getTrackbarPos('Background pixels min std', 'Background Subtraction')

# Initialize tracking variables
history = []
is_trend_improving = False

next_frame = True

stare_time_counter = 0

step_and_stare = False

while cap.isOpened():

    startFrameTime = time.time()

    # Read a frame from the video
    if next_frame:
        ret, frame = cap.read()
        if not ret:
            break

        frame = imutils.resize(frame, width)

        resized_frame = frame

        blur_kernel = cv2.getTrackbarPos('Blur', 'Background Subtraction')

        if blur_kernel > 0:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            start = time.time()
            blurred_image = cv2.blur(frame, (blur_kernel, blur_kernel), 0)
            end = time.time()
            t1 = round((end - start) * 1000, 1)

            # Subtract blurred image from original image
            start = time.time()
            highPass_image = frame.astype(np.int16) - blurred_image.astype(np.int16) + 128
            end = time.time()
            t2 = round((end - start) * 1000, 1)

            # Clip the result to ensure it stays within the uint8 range
            start = time.time()
            highPass_image = np.clip(highPass_image, 0, 255).astype(np.uint8)
            end = time.time()
            t3 = round((end - start) * 1000, 1)

            t.append(t1 + t2 + t3)

            # print(f'{t1}msec {t2}msec {t3}msec - total {np.mean(t):.1f}msec')

            cv2.imshow('Blured', blurred_image)
            cv2.imshow('High Pass Image', highPass_image)

            frame = highPass_image

        historyCounter += 1

        # region trackbars
        if total_frames > 0:
            cv2.setTrackbarPos('Seek', 'Background Subtraction', frame_number)

        newHistory = cv2.getTrackbarPos('History Length', 'Background Subtraction')
        if newHistory != historyLength:
            historyLength = newHistory
            bg_subtractor.setHistory(historyLength)
            historyCounter = 0

        new_std_multiplier = cv2.getTrackbarPos('Foreground th. std multiplier', 'Background Subtraction')
        if new_std_multiplier != std_multiplier:
            std_multiplier = new_std_multiplier
            varThreshold = std_multiplier ** 2
            bg_subtractor.setVarThreshold(varThreshold)

        new_min_pixel_std = cv2.getTrackbarPos('Background pixels min std', 'Background Subtraction')
        if new_min_pixel_std != min_pixel_std:
            min_pixel_std = new_min_pixel_std
            minVar = min_pixel_std ** 2
            bg_subtractor.setVarMin(minVar)

        new_erode = cv2.getTrackbarPos('Erode', 'Morphology')
        if new_erode != erode_kernel:
            erode_kernel = new_erode

        new_dilate = cv2.getTrackbarPos('Dilate', 'Morphology')
        if new_dilate != dilate_kernel:
            dilate_kernel = new_dilate

        # endregion

        # Apply background subtraction
        # fg_mask = bg_subtractor.apply(frame, None, -1)
        if frame_number % stare_time == 0 and step_and_stare:  # reset the model
            # We update the background model all the staring period (and not for example only for
            # 10frames). This would improve the performance of the detector along all the staring period.
            fg_mask = bg_subtractor.apply(frame, learningRate=1.0)
            stare_time_counter = 0
        else:
            fg_mask = bg_subtractor.apply(frame)
            stare_time_counter += 1

        # Get the background image
        background_image = bg_subtractor.getBackgroundImage()

        # Convert the frame and background to grayscale if not already
        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        background_gray = cv2.cvtColor(background_image, cv2.COLOR_BGR2GRAY)

        # Subtract the frame from the background image
        difference = gray_frame.astype(float) - background_gray.astype(float)

        # Apply the foreground mask to focus only on foreground pixels
        foreground_difference = abs(np.where(fg_mask > 0, difference, 0))

        # Normalize the difference for visualization (optional)
        normalized_difference = cv2.normalize(foreground_difference, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

        jet_colormap = cv2.applyColorMap(normalized_difference, cv2.COLORMAP_JET)

        fg_mask_morph = fg_mask

        if erode_kernel > 0:
            fg_mask_morph = cv2.erode(fg_mask, np.ones((erode_kernel, erode_kernel), np.uint8), iterations=1)
            # fg_mask_morph = cv2.medianBlur(fg_mask, erode_kernel)

        if dilate_kernel > 0:
            fg_mask_morph = cv2.dilate(fg_mask_morph, np.ones((dilate_kernel, dilate_kernel), np.uint8), iterations=1)

        # Subtract the final morphologically processed mask from the original
        diff_mask = cv2.subtract(fg_mask, fg_mask_morph)

        # Threshold the result to ensure it's binary
        _, diff_mask = cv2.threshold(diff_mask, 127, 255, cv2.THRESH_BINARY)

        # Define a kernel to count neighbors (3x3)
        kernel = np.ones((3, 3), dtype=np.uint8)
        kernel[1, 1] = 0  # Exclude the central pixel

        # Convolve to count pixel and neighbor values
        neighbor_count = cv2.filter2D(diff_mask, -1, kernel)

        # Isolated pixels are those with a value of 255 and no neighbors
        isolated_pixels = (diff_mask == 255) & (neighbor_count == 0)
        isolated_pixels_mask = isolated_pixels.astype(np.uint8) * 255  # Convert to binary mask (0 or 255)

        # Count isolated pixels
        num_isolated_pixels.append(np.sum(isolated_pixels))

        response_time = 0.5  # [sec]
        response_time_frames = int(response_time * fps)

        # num_isolated_pixels = num_isolated_pixels[-response_time_frames:]

        stat_num_isolated_pixels = np.median(num_isolated_pixels)

        if frame_number % response_time_frames == 0 and calibrate_mog2_thresholds:

            num_isolated_pixels = []

            current_min_pixel_std = cv2.getTrackbarPos('Background pixels min std', 'Background Subtraction')

            # Append the current stat to history
            history.append(stat_num_isolated_pixels)
            if len(history) > history_length:
                history.pop(0)  # Keep history length fixed

            # Check if we have enough history to analyze trends
            if len(history) == history_length:
                # Calculate differences between consecutive values
                differences = [history[i + 1] - history[i] for i in range(len(history) - 1)]

                # Check for a trend
                average_change = abs(sum(differences) / len(differences))
                std = np.std(history)

                if average_change <= improvement_threshold and std <= std_threshold:
                    is_trend_improving = False
                else:
                    is_trend_improving = True

                # If no trend or trend decays, revert to initial value
                if not is_trend_improving:
                    set_min_pixels_std = initial_min_pixel_std - history_length
                    print(f"Frame num: {frame_number}, Trend has decayed. Set min std to: {set_min_pixels_std}.")
                    print(f'Isolated pixels history: {history}')
                    print(f'Isolated pixels history differences: {differences}')
                    print(f'Average change in differences: {average_change}')
                    print(f'History std: {std:.1f}')
                    cv2.setTrackbarPos('Background pixels min std', 'Background Subtraction', set_min_pixels_std)
                    calibrate_mog2_thresholds = False  # Stop calibration
                    stable_mog_2_thresholds = True
                else:
                    # If trend is improving, increment and continue
                    print(f"Frame num: {frame_number}, trend is improving with min std = {initial_min_pixel_std}. Incrementing value ({stat_num_isolated_pixels:.0f} isolated pixels).")
                    initial_min_pixel_std = current_min_pixel_std
                    current_min_pixel_std += 1
                    cv2.setTrackbarPos('Background pixels min std', 'Background Subtraction', current_min_pixel_std)

            # Handle cases where we don't yet have enough history
            else:
                # Increment initially to explore
                current_min_pixel_std += 1
                cv2.setTrackbarPos('Background pixels min std', 'Background Subtraction', current_min_pixel_std)

        if stare_time_counter > min_time_for_detections:

            (numLabels, labels, stats, centroids) = cv2.connectedComponentsWithStats(fg_mask_morph, 8, cv2.CV_32S)

            for i in range(1, numLabels):
                startX = stats[i, cv2.CC_STAT_LEFT]
                startY = stats[i, cv2.CC_STAT_TOP]
                endX = startX + stats[i, cv2.CC_STAT_WIDTH]
                endY = startY + stats[i, cv2.CC_STAT_HEIGHT]

                # Crop the ROI from the foreground difference image
                roi = foreground_difference[startY:endY, startX:endX]

                sum_detected = np.sum(roi)

                # Apply sigmoid function to scale the sum
                k = 0.0005  # Steepness of the sigmoid (adjust as needed)
                x0 = 5000  # Midpoint of the sigmoid (adjust based on expected ranges)
                vmd_score = 1 / (1 + np.exp(-k * (sum_detected - x0)))

                # Prepare text to display
                text = f"{vmd_score:.2f}"  # Format to 2 decimal places

                # Put text on the jet_colormap image
                text_position = (startX, startY - 5)  # Position above the upper-left corner
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 0.5
                thickness = 1

                cv2.rectangle(jet_colormap, (startX, startY), (endX, endY), (255, 255, 255), 2)
                cv2.putText(jet_colormap, text, text_position, font, font_scale, (255, 255, 255), thickness)
                color = (0, 255, 0)
                if vmd_score > filter_th:
                    cv2.putText(resized_frame, text, text_position, font, font_scale, color, thickness)
                    cv2.rectangle(resized_frame, (startX, startY), (endX, endY), color, 2)

        # Add frame number to the upper-left corner
        cv2.putText(resized_frame, f'Frame: {frame_number}', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2,
                    cv2.LINE_AA)

        cv2.putText(resized_frame, f'Isolated Pixels: {stat_num_isolated_pixels:.1f}', (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2, cv2.LINE_AA)

        if historyCounter <= historyLength:
            cv2.putText(resized_frame, 'Building history', (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2,
                        cv2.LINE_AA)
        elif not calibrate_mog2_thresholds and not stable_mog_2_thresholds and init_mog_2_calib:
            calibrate_mog2_thresholds = True

        if calibrate_mog2_thresholds:
            cv2.putText(resized_frame, 'Calibrating thresholds', (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2,
                        cv2.LINE_AA)

        if stable_mog_2_thresholds and mode_step_and_stare:
            step_and_stare = True


        if save_video:
            out.write(resized_frame)

        # Stack the original frame and foreground mask horizontally
        result = cv2.hconcat([resized_frame, cv2.cvtColor(fg_mask, cv2.COLOR_GRAY2BGR)])

        if not play_video:
            next_frame = False

    # Display the result
    cv2.imshow('Morphology', fg_mask_morph)
    cv2.imshow('Background Subtraction', result)
    cv2.imshow('isolated pixels', isolated_pixels_mask)
    cv2.imshow("Foreground Difference", jet_colormap)

    # Get the key pressed
    key = cv2.waitKey(frame_wait)
    if key & 0xFF == 27:  # ESC key
        break
    elif key & 0xFF == ord(' '):  # Space key to toggle frame_wait
        play_video = not play_video
        if not play_video:
            next_frame = False
        else:
            next_frame = True

    if total_frames > 0:
        new_position = cv2.getTrackbarPos('Seek', 'Background Subtraction')
        if new_position != frame_number:
            frame_number = new_position
            cv2.setTrackbarPos('Seek', 'Background Subtraction', new_position)
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
            historyCounter = 0
        else:
            frame_number += 1
    else:
        frame_number += 1

    # print(f'Frame time {round((time.time()-startFrameTime)*1000, 1)}')

# Release resources
if save_video:
    cap.release()
cv2.destroyAllWindows()
