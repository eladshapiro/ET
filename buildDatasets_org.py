import warnings
warnings.filterwarnings("ignore", message="The value of the smallest subnormal")

import csv
import sys
import time

import pandas as pd
import cv2 as cv
import glob
import os
import re
import shutil
import numpy as np
import json
import random
from tqdm import tqdm
from sklearn.model_selection import train_test_split

from prettytable import PrettyTable

from datetime import datetime
from collections import Counter

from utils import read_config
from PIL import Image
import imagehash

from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler

import cv2


def thermal_augmentation_func(image, contrastScale_range, contrastFlip_probability, offset_range,
                              blur_range, noiseSTD_range):
    # TODO: add turbulence augmentation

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

    return noisy_image


# if adding this. compare before after results on true unseen data
def custom_augmentation(img):
    return thermal_augmentation_func(img,
                                     contrastScale_range=(0.5, 1.2),
                                     contrastFlip_probability=0.5,
                                     offset_range=(-50, 50),
                                     blur_range=[0, 3, 5],
                                     noiseSTD_range=(0, 25))


def balance_dataset_with_augmentation(train_info_dict, target_images_num=None):
    """
    Augments images for classes with fewer files such that all classes end up with the same
    number of images. For each class, the target number is determined by either the provided
    `target_images_num` or by the maximum number of images found among all classes.

    For each class:
      - If the current number of images (imagesNum + baseCount) is lower than the target,
        randomly select existing images.
      - Apply custom augmentation to the selected image.
      - Save the augmented image with a new, unique filename.
      - Finally, update the dataset counts using `update_info_dict_counts`.

    Args:
        train_info_dict (dict): Nested dictionary with training information. Each inner dictionary
            should have keys such as 'imagesNum', 'baseCount', and 'path'.
        target_images_num (int, optional): Desired number of images per class. If provided, all classes
            are augmented to have this number; otherwise, the class with the highest image count defines the target.
    """
    # Step 1: Determine the target number of images per class
    max_images_num = 0
    for ch_num, class_dict in train_info_dict.items():
        for class_name, metrics in class_dict.items():
            images_num = metrics['imagesNum'] + metrics['baseCount']
            if images_num > max_images_num:
                max_images_num = images_num

    if target_images_num is not None:
        max_images_num = int(target_images_num)

    # Step 2: For each class, augment images until the class has the target count
    for ch_num, class_dict in train_info_dict.items():
        for class_name, metrics in class_dict.items():
            current_count = metrics['imagesNum'] + metrics['baseCount']
            augment_count = max_images_num - current_count

            if augment_count > 0:
                images_path = metrics['path']  # Directory where the images are stored
                image_files = os.listdir(images_path)

                if not image_files:
                    print(f"No images found in {images_path}. Skipping augmentation for class {class_name}.")
                    continue

                # Create augmented images until reaching the target count
                for i in tqdm(range(augment_count), total=augment_count, desc=f"Augmenting class: {class_name}",
                              unit="image"):
                    # Randomly select an existing image for augmentation
                    chosen_file = np.random.choice(image_files)
                    image_path = os.path.join(images_path, chosen_file)
                    image = cv2.imread(image_path)
                    if image is None:
                        print(f"Failed to read image {image_path}. Skipping this file.")
                        continue

                    # Apply custom augmentation to the selected image
                    aug_image = custom_augmentation(image)

                    # Generate a unique filename for the augmented image
                    base_name, ext = os.path.splitext(chosen_file)
                    new_file_name = f"aug_{base_name}_{i}{ext}"
                    new_file_path = os.path.join(images_path, new_file_name)

                    # Save the augmented image
                    cv2.imwrite(new_file_path, aug_image)

    # Step 3: Update the dataset counts after augmentation
    update_info_dict_counts(train_info_dict)


def remove_duplicates(df):

    print('Finding duplicates in xgboost dataset...')

    # Step 1: Remove exact duplicates
    df = df.drop_duplicates()

    # Step 2: Normalize numerical features for clustering
    numerical_cols = df.select_dtypes(include=["number"]).columns.difference(["objectID"])
    scaler = StandardScaler()

    # Step 3: Apply DBSCAN for near-duplicate detection within each class
    unique_classes = df["User Class"].unique()

    balanced_deduplicated = []
    for user_class in unique_classes:
        class_subset = df[df["User Class"] == user_class].copy()
        class_scaled = scaler.fit_transform(class_subset[numerical_cols])
        dbscan = DBSCAN(eps=0.3, min_samples=2)  # Adjust 'eps' as needed
        clusters = dbscan.fit_predict(class_scaled)
        class_subset["cluster"] = clusters
        deduplicated_class = class_subset.groupby("cluster", group_keys=False).first().reset_index(drop=True)
        balanced_deduplicated.append(deduplicated_class)

    # Combine all classes back into a single DataFrame
    df_deduplicated = pd.concat(balanced_deduplicated).reset_index(drop=True)
    df_deduplicated = df_deduplicated.drop(columns=["cluster"], errors='ignore')

    return df_deduplicated


def update_info_dict_counts(info_dict):
    for ch_num, class_dict in info_dict.items():
        for class_name, metrics in class_dict.items():
            images_path = metrics['path']
            event_numbers = set()
            image_count = 0
            others_count = 0

            # Iterate through image files to extract event numbers and count images
            for image_file in os.listdir(images_path):
                event_number = image_file.split('_')[0]
                event_numbers.add(event_number)
                if not image_file[0].isdigit():
                    others_count += 1
                else:
                    image_count += 1

            # Update 'eventsNum' and 'imagesNum' in train_info_dict
            metrics['eventsNum'] = len(event_numbers)
            metrics['imagesNum'] = image_count
            metrics['baseCount'] = others_count


def balance_dataset(train_info_dict, target_images_num=None):
    # Step 1: Find the class with the lowest "imagesNum"
    min_images_num = float('inf')

    for ch_num, class_dict in train_info_dict.items():
        for class_name, metrics in class_dict.items():
            images_num = metrics['imagesNum']
            if images_num < min_images_num:
                min_images_num = images_num

    if target_images_num is not None:
        min_images_num = int(target_images_num)

    # Step 2: Calculate the number of images to delete from each class
    for ch_num, class_dict in train_info_dict.items():
        for class_name, metrics in class_dict.items():
            images_num = metrics['imagesNum']
            delete_count = images_num - min_images_num

            # Step 3: Randomly delete excess images from each class with weighting
            if delete_count > 0:
                images_path = metrics['path']  # Path to the images directory for the class
                image_files = os.listdir(images_path)

                # Extract object IDs from filenames (assuming object ID is the prefix)
                object_ids = [file.split('_')[0] for file in image_files]

                # Count occurrences of each object ID
                object_id_counts = Counter(object_ids)

                # Assign weights based on occurrences
                weights = [object_id_counts[file.split('_')[0]] for file in image_files]
                weights = np.array(weights)  # Convert to numpy array
                weights = weights / weights.sum()  # Normalize weights

                # Ensure delete_count is not greater than the number of available files
                delete_count = min(delete_count, len(image_files))

                # The intent of weighted deletion is to reduce over-representation of frequently occurring object IDs

                # Perform weighted sampling without replacement
                images_to_delete = np.random.choice(
                    image_files, size=delete_count, replace=False, p=weights
                )

                # Delete selected images
                for image_to_delete in images_to_delete:
                    image_path = os.path.join(images_path, image_to_delete)
                    if os.path.exists(image_path):
                        os.remove(image_path)
                    else:
                        print(f"File not found, skipping: {image_path}")

    # Step 4: Count the number of unique events and update 'eventsNum' and 'imagesNum'
    update_info_dict_counts(train_info_dict)


def get_folder_size(folder_path):
    total_size = 0

    for dirpath, dirnames, filenames in os.walk(folder_path):
        for filename in filenames:
            filepath = os.path.join(dirpath, filename)
            total_size += os.path.getsize(filepath)

    return round(total_size / (1024.0 ** 2))  # in mb


def print_results_table(train_info_dict, test_info_dict, dataset_folder, min_dim, max_dim, head_margin, tail_margin):
    table = PrettyTable()
    table.field_names = ["Class", "Train", "Test"]
    table.add_row(['', 'events (newImg + baseImg)', 'events (newImg + baseImg)'])

    # Loop through channels and classes to populate the table
    for ch_num, class_dict in train_info_dict.items():
        for class_name, metrics in class_dict.items():
            train_metrics = f"{metrics['eventsNum']} ({metrics['imagesNum']} + {metrics['baseCount']})"
            test_metrics = f"{test_info_dict[ch_num][class_name]['eventsNum']} ({test_info_dict[ch_num][class_name]['imagesNum']} + {test_info_dict[ch_num][class_name]['baseCount']})"
            table.add_row([class_name, train_metrics, test_metrics])

    file_path = os.path.join(dataset_folder, 'split_info.txt')
    with open(file_path, "w") as file_to_write:
        file_to_write.write(
            f'Image dimensions range (saved in real time): ({min_dim[0]}x{min_dim[1]}) --> ({max_dim}x{max_dim})\n')
        file_to_write.write(f'Video clip head/tail frames crop: {head_margin}/{tail_margin}\n')
        file_to_write.write(str(table))

    # Print the table
    print(f"Results for Channel {ch_num} ({get_folder_size(dataset_folder)}Mb)")
    print(f'Image dimensions range: ({min_dim[0]}x{min_dim[1]}) --> ({max_dim}x{max_dim})')
    print(f'Video clip head/tail frames crop: {head_margin}/{tail_margin}')
    print(table)
    print()


def get_ch_num_from_folder(subfolder):
    last_component = os.path.basename(subfolder)
    parts = last_component.split('_')
    channel_num = int(parts[-1])

    return channel_num


def update_info_dict(info_dict, input_ch_num, input_label, input_key, input_value):
    if input_ch_num not in info_dict:
        info_dict[input_ch_num] = {}

    if input_label not in info_dict[input_ch_num]:
        info_dict[input_ch_num][input_label] = {}

    info_dict[input_ch_num][input_label][input_key] = input_value

    return info_dict


def move_images(class_folder_path, subfolders, dest_folder, skip_frames, head_margin, tail_margin):
    for subfolder in subfolders:
        subfolder_path = os.path.join(class_folder_path, subfolder)

        # List all images in the subfolder
        images = [img for img in os.listdir(subfolder_path) if img.endswith('.png')]

        # remove tail/head images for non-background video clips
        if os.path.basename(class_folder_path) != 'Background':
            if len(images) > head_margin + tail_margin:
                images = images[head_margin:len(images) - tail_margin]
            else:
                # Handle the case where there's overlap between head and tail margins
                images = []

        if images:
            # Move images to the specified folder
            for img in images:
                src_path = os.path.join(subfolder_path, format(img))
                dest_path = os.path.join(dest_folder, format(img))

                shutil.move(src_path, dest_path)


def create_dataset(original_dataset_path, new_dataset_path, test_size, skipFrames, head_margin,
                   tail_margin):
    try:
        # Remove the entire directory and its contents
        shutil.rmtree(new_dataset_path)
    except FileNotFoundError:
        # If the directory doesn't exist, create it
        os.makedirs(new_dataset_path)

    train_info_dict = {}
    test_info_dict = {}

    train_path = os.path.join(new_dataset_path, 'train')
    test_path = os.path.join(new_dataset_path, 'test')

    ch_num = get_ch_num_from_folder(original_dataset_path)

    # Iterate over each class folder in the original dataset
    for class_folder in tqdm(os.listdir(original_dataset_path),
                             desc=f"Creating Datasets", unit="Classes"):
        time.sleep(0.01)  # without this tqdm creates new bar instead of updating the exsiting one
        class_folder_path = os.path.join(original_dataset_path, class_folder)

        if os.path.isdir(class_folder_path):
            # List all subfolders in the class folder
            subfolders = [subfolder for subfolder in os.listdir(class_folder_path) if
                          os.path.isdir(os.path.join(class_folder_path, subfolder))]

            if len(subfolders) < 2:
                print(
                    f'[Wraning] - Only 1 event in Ch_{ch_num}, class \'{class_folder}\'. Cannot perform split. Skipping this class.')
                continue

            # Perform train-test split for subfolders
            train_subfolders, test_subfolders = train_test_split(subfolders, test_size=test_size)  # , random_state=42)

            label = os.path.basename(class_folder_path)
            dest_train_folder = os.path.join(train_path, label)
            dest_test_folder = os.path.join(test_path, label)

            create_or_clear_directory(dest_train_folder)
            create_or_clear_directory(dest_test_folder)

            train_info_dict = update_info_dict(train_info_dict, ch_num, label, 'path', dest_train_folder)
            test_info_dict = update_info_dict(test_info_dict, ch_num, label, 'path', dest_test_folder)

            # Move images from the training subfolders to the train_path
            move_images(class_folder_path, train_subfolders, dest_train_folder, skipFrames, head_margin, tail_margin)

            # Move images from the testing subfolders to the test_path
            move_images(class_folder_path, test_subfolders, dest_test_folder, skipFrames, head_margin, tail_margin)

    update_info_dict_counts(train_info_dict)
    update_info_dict_counts(test_info_dict)

    return train_info_dict, test_info_dict


def get_ch_id(file_path):
    match_id = re.search(r'_ID_(\d+)', file_path)
    match_channel = re.search(r'_Ch(\d+)\.', file_path)

    id_number = int(match_id.group(1)) if match_id else None
    ch_number = match_channel.group(1) if match_channel else None

    file_name, _ = os.path.splitext(os.path.basename(file_path))

    return id_number, ch_number, file_name


def create_or_clear_directory(folder_path):
    # Check if the directory exists
    if os.path.exists(folder_path):
        # If it exists, clear its content
        for filename in os.listdir(folder_path):
            file_path = os.path.join(folder_path, filename)
            try:
                if os.path.isfile(file_path) or os.path.islink(file_path):
                    os.unlink(file_path)
                elif os.path.isdir(file_path):
                    shutil.rmtree(file_path)
            except Exception as e:
                print(f"Failed to delete {file_path}. Reason: {e}")
    else:
        # If it doesn't exist, create it
        os.makedirs(folder_path)


def get_file_by_object_id_and_channel(folder_path, object_id, channel_number):
    file_list = os.listdir(folder_path)
    matched_file = None
    for file_name in file_list:
        # Be cerfull if changing the next line without the trailing '_' in it can pick for ID_4 for example, also ID_45.
        if f"ID_{object_id}_" in file_name and f"Ch{channel_number}" in file_name:
            matched_file = os.path.join(folder_path, file_name)
    # if matched_file is None:
    #     print(f'Cannot find file for ID {object_id}')
    return matched_file


def calculate_perceptual_hash(image_path):
    """Compute perceptual hash for an image as an integer."""
    img = Image.open(image_path)
    return int(str(imagehash.phash(img)), 16)


startRunTime = time.time()

with open('basePath.txt', 'r') as file:
    mainFolder = file.readline().strip()

folderName = 'realTime'
resultsDir = os.path.join(mainFolder, 'outResults', folderName)
dataFolder = os.path.join(resultsDir, 'Data')
jsonFolder = os.path.join(resultsDir, 'Events_History_Data')
base_dataset_folder = os.path.join(mainFolder, 'outResults/Datasets/CNN_base_theraml_dataset_wo_similarities')

anomalyFilesPath = glob.glob(os.path.join(dataFolder, 'classificationTrainEvents*.csv'))

# head_margin [frames] - The number of initial frames to exclude from the video clip and dataframe of the motion
# events. This should be typically be low because beginning of events almost don't contain any noise. It's more
# important to crop the end of an event.
head_margin = 5

# tail_margin [frames] - The number of trailing frames to exclude from the end of the clip and dataframe of motion
# events. This aspect is particularly significant because, at the end of the clip, there is a period of inactivity or
# dead time. Excluding these frames helps in ensuring that only relevant frames are captured, as during this phase,
# incidental noises might otherwise be incorrectly classified as part of the event.
tail_margin = 15

# print('\nSpecify the frame-saving frequency: 1 - save all frames, 2 - save every 2 frames, etc... (1 is default)')
# skipFrames = int(input('Frame-saving frequency (press Enter for default): ') or '1')
skipFrames = 1

data_dict = {}
filesCounter = {}
temp_images_folder = {}
datasetFolder = {}
dfs = {}

similarity_threshold = 16
remove_cnn_similarities = True
remove_xgboost_similarities = False

print()

if remove_cnn_similarities:
    print('[INFO] Remove CNN similar images is On')
if remove_xgboost_similarities:
    print('[INFO] Remove XGBoost similar rows is On')

time.sleep(0.1)

# Define your minimum width and height
config = read_config('imageResizeValue.txt')
min_dim_width = int(config.get('min_dim_width'))
min_dim_height = int(config.get('min_dim_height'))
max_dim = int(config.get('max_dim'))
min_dim = (min_dim_width, min_dim_height)

for anomalyFilePath in anomalyFilesPath:
    match = re.search(r'_Ch_(\d+)', anomalyFilePath)
    channel_number = match.group(1)
    data_dict[channel_number] = pd.read_csv(anomalyFilePath)

    filesCounter[channel_number] = 0

    unique_user_labels = data_dict[channel_number]['User Class'].unique().tolist()
    unique_user_labels = [label for label in unique_user_labels if label is not np.nan]

    if 'Ambiguous' in unique_user_labels:
        unique_user_labels.remove('Ambiguous')

    temp_images_folder[channel_number] = os.path.join(resultsDir, 'temp_Images', f'Ch_{channel_number}')
    datasetFolder[channel_number] = os.path.join(resultsDir, 'Dataset', f'Ch_{channel_number}')
    source_images_folder = os.path.join(resultsDir, 'Images', f'Ch_{channel_number}')

    for label in unique_user_labels:
        folderPath = os.path.join(temp_images_folder[channel_number], label)
        create_or_clear_directory(folderPath)

    events_folders = [f.path for f in os.scandir(source_images_folder) if f.is_dir()]

    image_hashes = {}

    df = data_dict[channel_number]  # Retrieve the dataframe for the channel

    folder_map = {os.path.basename(os.path.normpath(path)): path for path in events_folders}

    # Iterate through each row in the dataframe
    for row_index, row in tqdm(df.iterrows(), total=len(df), desc=f"Preparing dataset (Ch {channel_number})", unit="rows"):
        object_ID = str(row['Object ID'])  # Convert to string to match folder names
        # event_path = next((path for path in events_folders if os.path.basename(os.path.normpath(path)) == object_ID),
        #                   None)
        event_path = folder_map.get(object_ID)  # O(1) lookup

        if channel_number not in dfs:
            dfs[channel_number] = []

        user_label = df.at[row_index, 'User Class']

        if user_label not in image_hashes:
            image_hashes[user_label] = {}  # Create a sub-dictionary if missing

        if (user_label is not np.nan) and (user_label != 'Ambiguous'):

            if event_path is not None:

                # Coping images files to labeled folder
                target_path = os.path.join(temp_images_folder[channel_number], user_label, object_ID)

                if remove_cnn_similarities:

                    os.makedirs(target_path, exist_ok=True)  # Ensure the target directory exists

                    existing_hashes = list(image_hashes[user_label].keys())

                    for img_name in os.listdir(event_path):
                        if img_name.endswith('.png'):
                            img_path = os.path.join(event_path, img_name)
                            if not os.path.isfile(img_path):
                                continue

                            img_hash = calculate_perceptual_hash(img_path)

                            # Vectorized Hamming distance check
                            if existing_hashes:
                                xor = np.bitwise_xor(existing_hashes, img_hash)
                                distances = np.unpackbits(xor.view(np.uint8)).reshape(xor.size, -1).sum(axis=1)
                                if np.any(distances < similarity_threshold):
                                    os.remove(img_path)  # Delete the non-unique image
                                    continue  # Not unique

                            # If unique, copy and store the hash
                            shutil.copy(img_path, os.path.join(target_path, img_name))
                            image_hashes[user_label][img_hash] = img_path
                            existing_hashes.append(img_hash)  # Update the list with the new hash


                else:

                    shutil.copytree(event_path, target_path)

                # Remove images that are out of allowed dimensions
                # Load dimensions from the CSV file
                dims_file = os.path.join(event_path, 'image_dims.csv')
                image_dims = {}

                if not os.path.exists(dims_file):
                    print(f"Dimensions file not found: {dims_file}")
                    continue

                with open(dims_file, 'r') as f:
                    reader = csv.DictReader(f)
                    for row in reader:
                        image_dims[row['image_name']] = (int(row['cropped_height']), int(row['cropped_width']))

                for img in os.listdir(target_path):
                    if img in image_dims:
                        cropped_height, cropped_width = image_dims[img]
                        if not (min_dim_width <= cropped_width <= max_dim and min_dim_height <= cropped_height <= max_dim):
                            img_path = os.path.join(target_path, img)
                            os.remove(img_path)
                    else:
                        print(f"Image {img} not found in dimensions file.")

            # For each event extract bounding boxes to get full event span over time
            jsonFilePath = get_file_by_object_id_and_channel(jsonFolder, object_ID, channel_number)

            if jsonFilePath is not None:

                with open(jsonFilePath, 'r') as file:
                    loaded_data = json.load(file)

                startFrame = loaded_data["startFrame"]
                endFrame = loaded_data["endFrame"]
                bbox = loaded_data["path_history"]['bbox']
                cX = [int((x1 + x2) / 2) for x1, y1, x2, y2, _ in bbox]
                cY = [int((y1 + y2) / 2) for x1, y1, x2, y2, _ in bbox]

                # Inject them into path_history
                loaded_data['path_history']['cX'] = cX
                loaded_data['path_history']['cY'] = cY

                loaded_data['path_history']['instantaneous_vX'] = loaded_data["path_history"]['instantaneous_velocity'][0]
                loaded_data['path_history']['instantaneous_vY'] = loaded_data["path_history"]['instantaneous_velocity'][1]

                path_history = loaded_data['path_history']
                path_history.pop('bbox', None)
                path_history.pop('instantaneous_velocity', None)
                path_history.pop('detector', None)
                path_history.pop('class', None)  # Always removes 'class' if it exists
                df_events_features_history = pd.DataFrame.from_dict(path_history)
                df_events_features_history['User Class'] = user_label

                dfs[channel_number].append(df_events_features_history)

# Concatenate DataFrames by keys
df_events_features = {}
for key, value in dfs.items():
    df_events_features[key] = pd.concat(value, ignore_index=True)

for key in df_events_features:  # Iterate over all keys
    if remove_xgboost_similarities:
        df_events_features[key] = remove_duplicates(df_events_features[key])

    class_counts = df_events_features[key]["User Class"].value_counts()
    print()
    print("XGBoost class counts in the dataset:")
    print(class_counts)
    print(f'Num of rows in motion xgboost dataset, ch {key} : {len(df_events_features[key])}')
    print()

for channel in sorted(datasetFolder):

    dataset_value = datasetFolder[channel]
    images_value = temp_images_folder[channel]

    test_size = 0.2
    train_info_dict, test_info_dict = create_dataset(images_value, dataset_value, test_size, skipFrames,
                                                     head_margin, tail_margin)

    savePath = os.path.join(datasetFolder[channel], f'motion_modality.csv')
    df_events_features[channel].to_csv(savePath, index=False)  # To save without index

    time.sleep(0.1)
    print_results_table(train_info_dict, test_info_dict, dataset_value, min_dim, max_dim, head_margin, tail_margin)

    while True:

        merge_base_dataset = input(f'Merge with base thermal dataset from {base_dataset_folder} (y/n)?')
        if merge_base_dataset == 'y':
            break
        elif merge_base_dataset == 'n':
            break
        else:
            print("Invalid input. Please enter 'y' or 'n'")

    if merge_base_dataset == 'y':
        shutil.copytree(base_dataset_folder, dataset_value, dirs_exist_ok=True)

        update_info_dict_counts(train_info_dict)
        update_info_dict_counts(test_info_dict)

        print_results_table(train_info_dict, test_info_dict, dataset_value, min_dim, max_dim, head_margin, tail_margin)

    endRunTime = time.time()
    elapsed_time_minutes = (endRunTime - startRunTime) / 60
    # Print the result
    # print(f"Prepare dataset run time: {elapsed_time_minutes:.0f} minutes")

    while True:
        balance_dataset_option = input(
            'Augment images for classes with fewer images? Specify a target images number or enter (y) to use the maximum number or (n) to skip: '
        )
        if balance_dataset_option == 'y':
            balance_dataset_with_augmentation(train_info_dict)
            print_results_table(train_info_dict, test_info_dict, dataset_value, min_dim, max_dim, head_margin,
                                tail_margin)
            break
        elif balance_dataset_option.isdigit():
            balance_dataset_with_augmentation(train_info_dict, target_images_num=int(balance_dataset_option))
            print_results_table(train_info_dict, test_info_dict, dataset_value, min_dim, max_dim, head_margin,
                                tail_margin)
            break
        elif balance_dataset_option == 'n':
            break
        else:
            print("Invalid input. Please enter 'y', 'n', or a number.")

    # while True:
    #
    #     balance_dataset_option = input(
    #         'Weighted deleting of images from the longer events? Specify a target images number or enter (y) for '
    #         'minority number or (n) to skip: ')
    #     if balance_dataset_option == 'y':
    #         balance_dataset(train_info_dict)
    #         print_results_table(train_info_dict, test_info_dict, dataset_value, min_dim, max_dim, head_margin,
    #                             tail_margin)
    #         break
    #     elif balance_dataset_option.isdigit():
    #         balance_dataset(train_info_dict, target_images_num=int(balance_dataset_option))
    #         print_results_table(train_info_dict, test_info_dict, dataset_value, min_dim, max_dim, head_margin,
    #                             tail_margin)
    #         break
    #     elif balance_dataset_option == 'n':
    #         break
    #     else:
    #         print("Invalid input. Please enter 'y', 'n', or a number.")

        # copy dataset to dataset folders
    while True:

        copy_dataset_option = input('Copy dataset to datasets repository (better to document dataset after training '
                                    'and evaluate test results) - y/n?')

        if copy_dataset_option == 'y':

            source_folder = datasetFolder[channel]

            channel_folder = os.path.basename(source_folder)
            dest_base_folder = os.path.join(mainFolder, 'outResults', 'Datasets')
            current_datetime = datetime.now().strftime("%d_%m_%Y__%H_%M")
            user_postfix = input("Enter a postfix for the folder name: ")

            if user_postfix:
                dest_folder = os.path.join(dest_base_folder, channel_folder, 'CNN',
                                           f"{current_datetime}_{user_postfix}")
            else:
                dest_folder = os.path.join(dest_base_folder, channel_folder, 'CNN', current_datetime)

            os.makedirs(dest_folder, exist_ok=True)

            for item in tqdm(os.listdir(source_folder)):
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

shutil.rmtree(os.path.join(resultsDir, 'temp_Images'))


