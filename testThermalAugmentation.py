import cv2
import numpy as np


# Define the custom contrast flip function with scaling and offset
def custom_contrast_flip(image, contrastScale_range, contrastFlip_probability, offset_range,
                         blur_range, noiseSTD_range):
    contrastScale = np.random.uniform(*contrastScale_range)
    contrastFlip = np.random.rand() < contrastFlip_probability
    offset = np.random.uniform(*offset_range)
    noiseSTD = np.random.uniform(*noiseSTD_range)
    blur_kernel_size = np.random.choice(blur_range)

    # If contrastScale is negative, flip the contrast for each channel
    if contrastFlip:
        max_pixel_value = np.max(image, axis=(0, 1))
        min_pixel_value = np.min(image, axis=(0, 1))
        flipped_image = max_pixel_value - (image - min_pixel_value)
    else:
        flipped_image = image

    # Scale the contrast based on the absolute value of contrastScale for each channel
    scaled_image = flipped_image * contrastScale

    # Add an offset to all pixels for each channel
    offset_image = scaled_image + offset

    if blur_kernel_size != 0:
        blurred_image = cv2.GaussianBlur(offset_image, (blur_kernel_size, blur_kernel_size), 0)
    else:
        blurred_image = offset_image

    noise = np.random.normal(0, noiseSTD, blurred_image.shape)
    noisy_image = blurred_image + noise

    # Ensure pixel values are within the valid range [0, 255] for each channel
    noisy_image = np.clip(noisy_image, 0, 255)

    return noisy_image.astype(np.uint8)


# Video file path
video_path = '/home/eliran/Desktop/anomalyResults/testVideos/road_with_field_10min.mp4'

# Open the video file
cap = cv2.VideoCapture(video_path)

# Check if the video opened successfully
if not cap.isOpened():
    print("Error: Could not open video.")
    exit()

while True:
    # Read a frame from the video
    ret, frame = cap.read()

    # Break the loop if the video is finished
    if not ret:
        break

    # Apply the custom transformation to the frame
    transformed_frame = custom_contrast_flip(frame, contrastScale_range=(0.5, 1.2),
                                             contrastFlip_probability=0.5,
                                             offset_range=(-50, 50),
                                             blur_range=[0, 3, 5, 7],
                                             noiseSTD_range=(0, 25))

    # transformed_frame = custom_contrast_flip(frame, contrastScale_range=(1, 1),
    #                                          contrastFlip_probability=0,
    #                                          offset_range=(0, 0),
    #                                          blur_range=[0],
    #                                          noiseSTD_range=(0, 0))

    # Concatenate the original and transformed frames horizontally for display
    display_frame = np.hstack((frame, transformed_frame))

    # Display the frames
    cv2.imshow('Original vs Transformed', display_frame)

    # Break the loop if 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release the video capture and writer objects
cap.release()

# Close all OpenCV windows
cv2.destroyAllWindows()
