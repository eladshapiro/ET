import os
from tqdm import tqdm
import cv2


def crop_video(input_file, output_file, crop_margins, showVideo, FPS):
    # Open the video file
    cap = cv2.VideoCapture(input_file)

    # Get video properties
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    # fps = cap.get(cv2.CAP_PROP_FPS)  # this give output video twice as fast then the input
    fps = FPS
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) / 2)  # The /2 is due the the wierd

    # Extract crop margins
    crop_top, crop_bottom, crop_left, crop_right = crop_margins

    # Set up video writer
    fourcc = cv2.VideoWriter_fourcc(*'avc1')
    out = cv2.VideoWriter(output_file, fourcc, fps, (width - crop_left - crop_right, height - crop_top - crop_bottom))

    # Create a tqdm progress bar
    progress_bar = tqdm(total=total_frames, desc='Processing Frames')

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Crop the frame
        cropped_frame = frame[crop_top:height - crop_bottom, crop_left:width - crop_right]

        if showVideo:
            cv2.imshow('Cropped Video', cropped_frame)
            key = cv2.waitKey(1)

            if key == 27:
                break

        # Write the cropped frame to the output video
        out.write(cropped_frame)

        # Update the progress bar
        progress_bar.update(1)

    # Release video capture and writer
    cap.release()
    out.release()

    # Close the tqdm progress bar
    progress_bar.close()

    print(f"Video cropped and saved to {output_file}")


# Example usage
mainFolder = '/home/eliran/Desktop/anomalyResults/testVideos/LV13_SWIR_VSS_SONY'

input_video_file = 'Thermal_1.mp4'
output_video_file = 'Thermal_1_cropped.mp4'
crop_margins = [36, 35, 70, 68]  # [crop_top, crop_bottom, crop_left, crop_right]

# ---------------------------------
# Make sure the output video has the correct frame rate and length
# ---------------------------------

FPS = 30

showVideo = False  # setting to True slows down conversion

input_path = os.path.join(mainFolder, input_video_file)
output_path = os.path.join(mainFolder, output_video_file)
crop_video(input_path, output_path, crop_margins, showVideo, FPS)

# for i in range(1, 5):
#     input_video_file = f'Thermal_{i}.mp4'
#     output_video_file = f'Thermal_{i}_cropped.mp4'
#     input_path = os.path.join(mainFolder, input_video_file)
#     output_path = os.path.join(mainFolder, output_video_file)
#     crop_video(input_path, output_path, crop_margins, showVideo, FPS)
