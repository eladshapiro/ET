import os
import json
import random

import cv2
from collections import defaultdict
from tqdm import tqdm
import shutil
import pandas as pd
import numpy as np
import yaml
import time

from datetime import datetime

startRunTime = time.time()

# Read the base path from the file
with open('basePath.txt', 'r') as file:
    mainFolder = file.readline().strip()

Ch = 0

min_time = 1  # [sec]

folderName = 'realTime'
resultsDir = os.path.join(mainFolder, 'outResults', folderName, 'Events_History_Data')
videoDir = os.path.join(mainFolder, 'outResults', folderName)
yolo_dataset_main_path = os.path.join(videoDir, 'yolo_dataset')
yolo_dataset_images_train_path = os.path.join(yolo_dataset_main_path, 'images', 'train')
yolo_dataset_labels_train_path = os.path.join(yolo_dataset_main_path, 'labels', 'train')
yolo_dataset_images_val_path = os.path.join(yolo_dataset_main_path, 'images', 'val')
yolo_dataset_labels_val_path = os.path.join(yolo_dataset_main_path, 'labels', 'val')

output_video_path = os.path.join(yolo_dataset_main_path, 'output_video_with_bboxes.mp4')

dataFolder = os.path.join(videoDir, 'Data')

csv_file_path = os.path.join(dataFolder, f'classificationTrainEvents_Ch_{Ch}.csv')

channel = 'Ch' + str(Ch)

# Check if the folder exists
if os.path.exists(yolo_dataset_main_path):
    # Remove the folder
    shutil.rmtree(yolo_dataset_main_path)

os.makedirs(yolo_dataset_images_train_path)
os.makedirs(yolo_dataset_labels_train_path)
os.makedirs(yolo_dataset_images_val_path)
os.makedirs(yolo_dataset_labels_val_path)

df = pd.read_csv(csv_file_path)
# Exclude re-ID events from YOLO dataset
if 'Is ReID Event' in df.columns:
    df = df[df['Is ReID Event'].fillna(0) != 1]

# Extract unique classes from the 'Object ID' column, ignoring NaN values
unique_classes = df['User Class'].dropna().unique()
unique_classes = unique_classes[~np.isin(unique_classes, ['Background', 'Ambiguous'])]

# Create a dictionary to map each class to a unique number
class_to_number = {class_name: idx for idx, class_name in enumerate(unique_classes)}

# Manually create the YAML content
yaml_content = f"""path: {yolo_dataset_main_path}
train: images/train
val: images/val

# Classes
names:
"""

for class_name, idx in class_to_number.items():
    yaml_content += f"  {idx}: {class_name}\n"

# Save the YAML content to a file
yaml_file_path = os.path.join(yolo_dataset_main_path, 'data.yaml')
with open(yaml_file_path, 'w') as yaml_file:
    yaml_file.write(yaml_content)

print(f"YOLO YAML data saved to {yaml_file_path}")

# Initialize the dictionary to hold frame id as keys and list of bounding boxes as values
frame_bboxes = defaultdict(list)
video_files = {}

video_info_list = []
exclude_frames = set()  # Use a set to ensure uniqueness

# Iterate over all JSON files in the specified directory
for filename in tqdm(os.listdir(resultsDir), desc='Extracting bounding boxes'):

    # Extract the time from the beginning of the filename
    time_str = filename.split('sec')[0]
    time_val = float(time_str)

    if filename.endswith('.json') and channel in filename:

        file_path = os.path.join(resultsDir, filename)
        video_name = filename.replace('.json', '.mp4')
        video_path = os.path.join(videoDir, video_name)

        with open(file_path, 'r') as f:
            data = json.load(f)

        start_frame = data['startFrame']
        end_frame = data['endFrame']

        object_id = data['path_history']['objectID']

        if time_val >= min_time and object_id in df['Object ID'].values:

            user_class = df.loc[df['Object ID'] == object_id, 'User Class'].fillna('nan').values[0]
            if user_class != 'Background':
                for bbox in data['path_history']['bbox']:
                    frame_id = bbox[-1]  # Last element is the frame id
                    coordinates = bbox[:4]  # First four elements are the bounding box coordinates
                    frame_bboxes[frame_id].append(coordinates + [user_class, object_id])

            video_info_list.append((start_frame, file_path, video_path))

        else:
            # frames from short clips we filter can be part of frames in longer clips we don't filter. To avoid
            # situation where the is unmarked detection from short clip, leak to longer clips, we mark these frames to
            # exclude from out frames.
            exclude_frames.update(list(range(start_frame, end_frame + 1)))  # Convert range to list

# Convert the set back to a list if needed
exclude_frames = sorted(list(exclude_frames))

# Sort the list based on the start frame
video_info_list.sort()

video_files = {file_path: video_path for _, file_path, video_path in video_info_list}


# Function to convert bbox coordinates to YOLO format
def convert_to_yolo_format(x1, y1, x2, y2, img_width, img_height):
    centerX = (x1 + x2) / 2.0 / img_width
    centerY = (y1 + y2) / 2.0 / img_height
    width = (x2 - x1) / img_width
    height = (y2 - y1) / img_height
    return centerX, centerY, width, height


def save_message_frames(out):
    # Add the message to the black frame
    black_frame = np.zeros((frame_height, frame_width, 3), dtype=np.uint8)

    # Add the message to the black frame
    lines = ["Verify there are no misdetected targets", "Make sure the class labeling is correct"]
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.7
    color = (255, 255, 255)  # White color in BGR
    thickness = 2
    line_height = int(cv2.getTextSize(lines[0], font, font_scale, thickness)[0][1] * 2)

    for i, line in enumerate(lines):
        text_size, _ = cv2.getTextSize(line, font, font_scale, thickness)
        text_x = (frame_width - text_size[0]) // 2
        text_y = (frame_height // 2) + (i * line_height)
        cv2.putText(black_frame, line, (text_x, text_y), font, font_scale, color, thickness)

    # Display the message for 2 seconds (2 seconds * fps frames)
    message_duration = 10  # in seconds
    message_frames = int(message_duration * fps)

    for _ in range(message_frames):
        out.write(black_frame)

frames_w_BB_counter = 0
frames_wo_BB_counter = 0

margin = 3

mark_for_debug = True

# Initialize VideoWriter
fourcc = cv2.VideoWriter_fourcc(*'avc1')
out = None

# Process each video file
for file_path, video_path in tqdm(video_files.items(), desc='Save images and labels'):
    cap = cv2.VideoCapture(video_path)

    with open(file_path, 'r') as f:
        data = json.load(f)
        start_frame = data['startFrame']

    if not cap.isOpened():
        print(f"Error opening video file: {video_path}")
        continue

    # Get video properties for VideoWriter
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    if out is None:
        out = cv2.VideoWriter(output_video_path, fourcc, fps, (frame_width, frame_height))
        save_message_frames(out)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_BB = frame.copy()

        current_frame = int(cap.get(cv2.CAP_PROP_POS_FRAMES)) + start_frame
        frame_filename = os.path.join(yolo_dataset_images_train_path, f"{current_frame}.jpg")

        # We go over all video clips, so we want to prevent go over the same frame few times
        if not os.path.exists(frame_filename) and current_frame not in exclude_frames:

            save_image = False
            required_detections = 0

            if current_frame in frame_bboxes:
                label_filename = os.path.join(yolo_dataset_labels_train_path, f"{current_frame}.txt")
                if len(frame_bboxes[
                           current_frame]) > 0:  # change this for debug, to test more than 1 BB on frame change to >1 or >2
                    img_height, img_width = frame.shape[:2]
                    save_image = True
                    labels = []
                    for bbox in frame_bboxes[current_frame]:
                        x1, y1, x2, y2, user_class, object_id = bbox
                        if user_class == 'Ambiguous' or user_class == 'nan':
                            save_image = False
                            break
                        x1 += margin
                        y1 += margin
                        x2 -= margin
                        y2 -= margin
                        centerX, centerY, width, height = convert_to_yolo_format(x1, y1, x2, y2, img_width, img_height)
                        labels.append(f"{class_to_number[user_class]} {centerX} {centerY} {width} {height}")

                        required_detections += 1

                        if mark_for_debug:
                            cv2.rectangle(frame_BB, (x1, y1), (x2, y2), (0, 255, 255), 2)
                            cv2.putText(frame_BB, f'ID{object_id} {user_class}', (x1 - 2, y1 - 4),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255),
                                        1, cv2.LINE_AA)

                    if save_image:
                        # Write the labels to the txt file
                        with open(label_filename, 'w') as label_file:
                            label_file.write('\n'.join(labels))

                        frames_w_BB_counter += 1

            elif frames_wo_BB_counter < frames_w_BB_counter:
                frames_wo_BB_counter += 1
                save_image = True

            if save_image:
                # Write the image
                cv2.imwrite(frame_filename, frame)  # save all image, with or without bounding boxes

                cv2.putText(frame_BB, f'Frame Num: {current_frame}', (5, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                            (0, 255, 255), 2,
                            cv2.LINE_AA)

                cv2.putText(frame_BB, f'Required Detections: {required_detections}', (5, 50), cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, (0, 255, 255), 2,
                            cv2.LINE_AA)

                out.write(frame_BB)

    cap.release()

# Release the VideoWriter
if out is not None:
    out.release()

# move files to validation set
# List all image files in the training images path
image_files = [f for f in os.listdir(yolo_dataset_images_train_path) if
               os.path.isfile(os.path.join(yolo_dataset_images_train_path, f))]
random.shuffle(image_files)

# Calculate 20% of total files
num_files_to_move = int(0.2 * len(image_files))

# Select 20% random files
files_to_move = image_files[:num_files_to_move]

# Move selected image files
for file_name in files_to_move:
    image_src = os.path.join(yolo_dataset_images_train_path, file_name)
    label_src = os.path.join(yolo_dataset_labels_train_path, file_name.replace('.jpg', '.txt'))

    image_dest = os.path.join(yolo_dataset_images_val_path, file_name)
    label_dest = os.path.join(yolo_dataset_labels_val_path, file_name.replace('.jpg', '.txt'))

    shutil.move(image_src, image_dest)
    if os.path.exists(label_src):  # some images don't have boudning boxes, so we have nothing to move
        shutil.move(label_src, label_dest)

print(f'Num of images with detections and label files {frames_w_BB_counter}.')
print(f'Num of background images {frames_wo_BB_counter}.')
print(f'Total number of image files {frames_w_BB_counter + frames_wo_BB_counter}')
print(f"Moved {num_files_to_move} files to validation folders.")

# copy dataset to dataset folders
while True:

    copy_dataset_option = input('Copy dataset to datasets repository (better to document dataset after training '
                                'and evaluate test results) - y/n?')

    if copy_dataset_option == 'y':

        source_folder = yolo_dataset_main_path

        channel_folder = 'Ch_' + str(Ch)
        dest_base_folder = os.path.join(mainFolder, 'outResults', 'Datasets')
        current_datetime = datetime.now().strftime("%d_%m_%Y__%H_%M")
        user_postfix = input("Enter a postfix for the folder name: ")

        if user_postfix:
            dest_folder = os.path.join(dest_base_folder, channel_folder, 'YOLO', f"{current_datetime}_{user_postfix}")
        else:
            dest_folder = os.path.join(dest_base_folder, channel_folder, 'YOLO', current_datetime)

        os.makedirs(dest_folder, exist_ok=True)

        for item in os.listdir(source_folder):
            source_item = os.path.join(source_folder, item)
            dest_item = os.path.join(dest_folder, item)

            if os.path.isdir(source_item):
                shutil.copytree(source_item, dest_item)
            else:
                shutil.copy2(source_item, dest_item)

        print(f"Dataset has been copied to '{dest_folder}'")
        break
    elif copy_dataset_option == 'n':
        break


endRunTime = time.time()

elapsed_time_minutes = (endRunTime - startRunTime) / 60

# Print the result
print(f"Prepare YOLO dataset run time: {elapsed_time_minutes:.0f} minutes")

