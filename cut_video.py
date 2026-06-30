import cv2
import os
from tqdm import tqdm
import imutils


def cut_video(input_file, output_file, start_time, end_time, width):
    # Open the input video
    cap = cv2.VideoCapture(input_file)
    if not cap.isOpened():
        raise IOError(f"Cannot open video file {input_file}")

    # Get the video's frame rate and total frame count
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Calculate start and end frames
    start_frame = int(start_time * fps)
    end_frame = int(end_time * fps)

    # Make sure end_frame is not beyond the total frames
    if end_frame > total_frames:
        end_frame = total_frames

    # Set the video to start at the desired frame
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    # Get video properties
    ret, frame = cap.read()
    if width is not None:
        frame = imutils.resize(frame, width=width)
    width = frame.shape[1]
    height = frame.shape[0]
    fourcc = cv2.VideoWriter_fourcc(*'avc1')  # Codec for MP4 files

    # Create the VideoWriter object
    out = cv2.VideoWriter(output_file, fourcc, fps, (width, height))

    # Progress bar
    total_cut_frames = end_frame - start_frame
    print(f"Cutting video from {start_time}s to {end_time}s...")
    with tqdm(total=total_cut_frames, desc="Processing Frames", unit="frame") as pbar:
        current_frame = start_frame
        while current_frame < end_frame:
            ret, frame = cap.read()
            if not ret:
                break
            frame = imutils.resize(frame, width=width)
            out.write(frame)
            current_frame += 1
            pbar.update(1)  # Update the progress bar

    # Release resources
    cap.release()
    out.release()
    print(f"Video saved to {output_file}")


# Folder path
folder = '/home/eliran/Desktop/anomalyResults/testVideos/AION/scene_2'

# --------------------- Thermal ------------

width = 640
input_file = os.path.join(folder, "thermal.mp4", )

start_time = 0
end_time = 600
output_file = os.path.join(folder, "thermal_train.mp4")
cut_video(input_file, output_file, start_time, end_time, width)

start_time = 601
end_time = 30 * 60
output_file = os.path.join(folder, "thermal_test.mp4")
cut_video(input_file, output_file, start_time, end_time, width)

# --------------------- Day ------------

width = None
input_file = os.path.join(folder, "day.mp4", )

start_time = 0
end_time = 600
output_file = os.path.join(folder, "day_train.mp4")
cut_video(input_file, output_file, start_time, end_time, width)

start_time = 601
end_time = 30 * 60
output_file = os.path.join(folder, "day_test.mp4")
cut_video(input_file, output_file, start_time, end_time, width)
