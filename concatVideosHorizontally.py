import cv2
from tqdm import tqdm
import os


def concatenate_videos_horizontal(video1_path, video2_path, output_path):
    # Open video files
    cap1 = cv2.VideoCapture(video1_path)
    cap2 = cv2.VideoCapture(video2_path)

    # Get video properties
    width1 = int(cap1.get(3))
    height1 = int(cap1.get(4))
    width2 = int(cap2.get(3))
    height2 = int(cap2.get(4))

    # Ensure both videos have the same height
    min_height = min(height1, height2)

    # Create VideoWriter object
    fourcc = cv2.VideoWriter_fourcc(*'avc1')
    out = cv2.VideoWriter(output_path, fourcc, 30.0, (width1 + width2, min_height))

    # Concatenate videos horizontally
    for _ in tqdm(range(int(cap1.get(cv2.CAP_PROP_FRAME_COUNT)))):
        ret1, frame1 = cap1.read()
        ret2, frame2 = cap2.read()

        if not ret1 or not ret2:
            break

        # Resize frames to the common height
        frame1 = cv2.resize(frame1, (width1, min_height))
        frame2 = cv2.resize(frame2, (width2, min_height))

        # Concatenate frames horizontally
        concatenated_frame = cv2.hconcat([frame1, frame2])

        # Write the concatenated frame to the output video
        out.write(concatenated_frame)

    # Release video capture and writer objects
    cap1.release()
    cap2.release()
    out.release()


if __name__ == "__main__":
    basePath = '/home/eliran/Desktop/anomalyResults/outResults/realTime_day_test/Videos/'
    # Replace these paths with the paths to your input videos
    video1_path = os.path.join(basePath, 'trackerVideo_Sensor_60_part_1.mp4')
    video2_path = os.path.join(basePath, 'day_axon.mp4')

    # Replace this with the desired output path
    output_path = os.path.join(basePath, 'thermal_vmd_left_elsec--right_axon.mp4')

    concatenate_videos_horizontal(video1_path, video2_path, output_path)
