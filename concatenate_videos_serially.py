import os
import cv2
from tqdm import tqdm


def concatenate_videos(video_dir, video_files, output_file):
    # Create the full paths for the video files
    video_files = [os.path.join(video_dir, f) for f in video_files]

    total_frames = 0

    # Calculate total frames for progress bar
    for video_file in video_files:
        cap = cv2.VideoCapture(video_file)
        total_frames += int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()

    # Get the frame width, height, and fps from the first video
    cap = cv2.VideoCapture(video_files[0])
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()

    # Define the codec and create VideoWriter object
    fourcc = cv2.VideoWriter_fourcc(*'avc1')  # You can use other codecs as well
    out = cv2.VideoWriter(os.path.join(video_dir, output_file), fourcc, fps, (frame_width, frame_height))

    with tqdm(total=total_frames, desc="Processing frames") as pbar:
        for video_file in video_files:
            cap = cv2.VideoCapture(video_file)
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                out.write(frame)
                pbar.update(1)
            cap.release()

    out.release()


# Path to the directory containing video files
video_dir = "/home/eliran/Downloads/elop_movie"

# List of specific video files to concatenate
# video_files = ["swimmers_1.mp4", "swimmers_2.mp4", "swimmers_3.mp4"]

# All files
video_files = [f for f in os.listdir(video_dir) if os.path.isfile(os.path.join(video_dir, f))]

# Output file
output_file = "AION_day_elop.mp4"

# Concatenate the videos
concatenate_videos(video_dir, video_files, output_file)
