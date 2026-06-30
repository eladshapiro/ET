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

    if contrastFlip:
        max_pixel_value = np.max(image, axis=(0, 1))
        min_pixel_value = np.min(image, axis=(0, 1))
        flipped_image = max_pixel_value - (image - min_pixel_value)
    else:
        flipped_image = image

    scaled_image = flipped_image * contrastScale
    offset_image = scaled_image + offset

    if blur_kernel_size != 0:
        blurred_image = cv2.GaussianBlur(offset_image, (blur_kernel_size, blur_kernel_size), 0)
    else:
        blurred_image = offset_image

    noise = np.random.normal(0, noiseSTD, blurred_image.shape)
    noisy_image = blurred_image + noise
    noisy_image = np.clip(noisy_image, 0, 255)

    return noisy_image


def custom_augmentation(img):
    return thermal_augmentation_func(img,
                                     contrastScale_range=(0.5, 1.2),
                                     contrastFlip_probability=0.5,
                                     offset_range=(-50, 50),
                                     blur_range=[0, 3, 5],
                                     noiseSTD_range=(0, 25))


def balance_dataset_with_augmentation(train_info_dict, target_images_num=None):
    max_images_num = 0
    for sensor_id, class_dict in train_info_dict.items():
        for class_name, metrics in class_dict.items():
            images_num = metrics['imagesNum'] + metrics['baseCount']
            if images_num > max_images_num:
                max_images_num = images_num

    if target_images_num is not None:
        max_images_num = int(target_images_num)

    for sensor_id, class_dict in train_info_dict.items():
        for class_name, metrics in class_dict.items():
            current_count = metrics['imagesNum'] + metrics['baseCount']
            augment_count = max_images_num - current_count

            if augment_count > 0:
                images_path = metrics['path']
                image_files = os.listdir(images_path)

                if not image_files:
                    print(f"No images found in {images_path}. Skipping augmentation for class {class_name}.")
                    continue

                for i in tqdm(range(augment_count), total=augment_count, desc=f"Augmenting class: {class_name}",
                              unit="image"):
                    chosen_file = np.random.choice(image_files)
                    image_path = os.path.join(images_path, chosen_file)
                    image = cv2.imread(image_path)
                    if image is None:
                        print(f"Failed to read image {image_path}. Skipping this file.")
                        continue

                    aug_image = custom_augmentation(image)

                    base_name, ext = os.path.splitext(chosen_file)
                    new_file_name = f"aug_{base_name}_{i}{ext}"
                    new_file_path = os.path.join(images_path, new_file_name)

                    cv2.imwrite(new_file_path, aug_image)

    update_info_dict_counts(train_info_dict)


def remove_duplicates(df):
    print('Finding duplicates in xgboost dataset...')

    df = df.drop_duplicates()

    numerical_cols = df.select_dtypes(include=["number"]).columns.difference(["objectID"])
    scaler = StandardScaler()

    unique_classes = df["User Class"].unique()

    balanced_deduplicated = []
    for user_class in unique_classes:
        class_subset = df[df["User Class"] == user_class].copy()
        class_scaled = scaler.fit_transform(class_subset[numerical_cols])
        dbscan = DBSCAN(eps=0.3, min_samples=2)
        clusters = dbscan.fit_predict(class_scaled)
        class_subset["cluster"] = clusters
        deduplicated_class = class_subset.groupby("cluster", group_keys=False).first().reset_index(drop=True)
        balanced_deduplicated.append(deduplicated_class)

    df_deduplicated = pd.concat(balanced_deduplicated).reset_index(drop=True)
    df_deduplicated = df_deduplicated.drop(columns=["cluster"], errors='ignore')

    return df_deduplicated


def update_info_dict_counts(info_dict):
    for sensor_id, class_dict in info_dict.items():
        for class_name, metrics in class_dict.items():
            images_path = metrics['path']
            event_numbers = set()
            image_count = 0
            others_count = 0

            for image_file in os.listdir(images_path):
                event_number = image_file.split('_')[0]
                event_numbers.add(event_number)
                if not image_file[0].isdigit():
                    others_count += 1
                else:
                    image_count += 1

            metrics['eventsNum'] = len(event_numbers)
            metrics['imagesNum'] = image_count
            metrics['baseCount'] = others_count


def balance_dataset(train_info_dict, target_images_num=None):
    min_images_num = float('inf')

    for sensor_id, class_dict in train_info_dict.items():
        for class_name, metrics in class_dict.items():
            images_num = metrics['imagesNum']
            if images_num < min_images_num:
                min_images_num = images_num

    if target_images_num is not None:
        min_images_num = int(target_images_num)

    for sensor_id, class_dict in train_info_dict.items():
        for class_name, metrics in class_dict.items():
            images_num = metrics['imagesNum']
            delete_count = images_num - min_images_num

            if delete_count > 0:
                images_path = metrics['path']
                image_files = os.listdir(images_path)

                object_ids = [file.split('_')[0] for file in image_files]
                object_id_counts = Counter(object_ids)

                weights = [object_id_counts[file.split('_')[0]] for file in image_files]
                weights = np.array(weights)
                weights = weights / weights.sum()

                delete_count = min(delete_count, len(image_files))

                images_to_delete = np.random.choice(
                    image_files, size=delete_count, replace=False, p=weights
                )

                for image_to_delete in images_to_delete:
                    image_path = os.path.join(images_path, image_to_delete)
                    if os.path.exists(image_path):
                        os.remove(image_path)
                    else:
                        print(f"File not found, skipping: {image_path}")

    update_info_dict_counts(train_info_dict)


def get_folder_size(folder_path):
    total_size = 0
    for dirpath, dirnames, filenames in os.walk(folder_path):
        for filename in filenames:
            filepath = os.path.join(dirpath, filename)
            total_size += os.path.getsize(filepath)
    return round(total_size / (1024.0 ** 2))  # in mb


def print_results_table(train_info_dict, test_info_dict, dataset_folder, min_dim, max_dim, head_margin, tail_margin,
                        header=""):
    table = PrettyTable()
    table.field_names = ["Class", "Train", "Test"]
    table.add_row(['', 'events (newImg + baseImg)', 'events (newImg + baseImg)'])

    # train_info_dict is keyed by sensor_id now
    for sensor_id, class_dict in train_info_dict.items():
        for class_name, metrics in class_dict.items():
            train_metrics = f"{metrics['eventsNum']} ({metrics['imagesNum']} + {metrics['baseCount']})"
            test_metrics = f"{test_info_dict[sensor_id][class_name]['eventsNum']} ({test_info_dict[sensor_id][class_name]['imagesNum']} + {test_info_dict[sensor_id][class_name]['baseCount']})"
            table.add_row([class_name, train_metrics, test_metrics])

    file_path = os.path.join(dataset_folder, 'split_info.txt')
    with open(file_path, "w") as file_to_write:
        file_to_write.write(
            f'Image dimensions range (saved in real time): ({min_dim[0]}x{min_dim[1]}) --> ({max_dim}x{max_dim})\n')
        file_to_write.write(f'Video clip head/tail frames crop: {head_margin}/{tail_margin}\n')
        file_to_write.write(str(table))

    if header:
        print(f'\n--- {header} ({get_folder_size(dataset_folder)}Mb) ---')
    else:
        print(f"\nResults ({get_folder_size(dataset_folder)}Mb)")
    print(f'Image dimensions range: ({min_dim[0]}x{min_dim[1]}) --> ({max_dim}x{max_dim})')
    print(f'Video clip head/tail frames crop: {head_margin}/{tail_margin}')
    print(table)
    print()


def update_info_dict(info_dict, input_sensor_id, input_label, input_key, input_value):
    if input_sensor_id not in info_dict:
        info_dict[input_sensor_id] = {}

    if input_label not in info_dict[input_sensor_id]:
        info_dict[input_sensor_id][input_label] = {}

    info_dict[input_sensor_id][input_label][input_key] = input_value

    return info_dict


def move_images(class_folder_path, subfolders, dest_folder, skip_frames, head_margin, tail_margin):
    for subfolder in subfolders:
        subfolder_path = os.path.join(class_folder_path, subfolder)

        images = [img for img in os.listdir(subfolder_path) if img.endswith(('.png', '.jpg'))]

        if os.path.basename(class_folder_path) != 'Background':
            if len(images) > head_margin + tail_margin:
                images = images[head_margin:len(images) - tail_margin]
            else:
                images = []

        if images:
            for img in images:
                src_path = os.path.join(subfolder_path, format(img))
                dest_path = os.path.join(dest_folder, format(img))
                shutil.move(src_path, dest_path)


def create_dataset(original_dataset_path, new_dataset_path, test_size, skipFrames, head_margin, tail_margin, sensor_id):
    try:
        shutil.rmtree(new_dataset_path)
    except FileNotFoundError:
        os.makedirs(new_dataset_path, exist_ok=True)

    train_info_dict = {}
    test_info_dict = {}
    all_test_object_ids = []

    train_path = os.path.join(new_dataset_path, 'train')
    test_path = os.path.join(new_dataset_path, 'test')

    for class_folder in tqdm(os.listdir(original_dataset_path),
                             desc=f"Creating Datasets", unit="Classes"):
        time.sleep(0.01)
        class_folder_path = os.path.join(original_dataset_path, class_folder)

        if os.path.isdir(class_folder_path):
            subfolders = [subfolder for subfolder in os.listdir(class_folder_path) if
                          os.path.isdir(os.path.join(class_folder_path, subfolder))]

            if len(subfolders) < 2:
                print(
                    f'[Warning] - Only 1 event in sensor_{sensor_id}, class \'{class_folder}\'. Cannot perform split. Skipping this class.')
                continue

            train_subfolders, test_subfolders = train_test_split(subfolders, test_size=test_size)
            all_test_object_ids.extend(test_subfolders)

            label = os.path.basename(class_folder_path)
            dest_train_folder = os.path.join(train_path, label)
            dest_test_folder = os.path.join(test_path, label)

            create_or_clear_directory(dest_train_folder)
            create_or_clear_directory(dest_test_folder)

            train_info_dict = update_info_dict(train_info_dict, sensor_id, label, 'path', dest_train_folder)
            test_info_dict = update_info_dict(test_info_dict, sensor_id, label, 'path', dest_test_folder)

            move_images(class_folder_path, train_subfolders, dest_train_folder, skipFrames, head_margin, tail_margin)
            move_images(class_folder_path, test_subfolders, dest_test_folder, skipFrames, head_margin, tail_margin)

    update_info_dict_counts(train_info_dict)
    update_info_dict_counts(test_info_dict)

    # Save test objectIDs so XGBoost uses the same split (prevents data leakage in fusion)
    test_objects_path = os.path.join(new_dataset_path, 'test_objects.json')
    with open(test_objects_path, 'w') as f:
        json.dump(all_test_object_ids, f)

    return train_info_dict, test_info_dict


def create_or_clear_directory(folder_path):
    if os.path.exists(folder_path):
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
        os.makedirs(folder_path, exist_ok=True)


def calculate_perceptual_hash(image_path):
    img = Image.open(image_path)
    return int(str(imagehash.phash(img)), 16)


# ---------------- MAIN ----------------
startRunTime = time.time()

with open('basePath.txt', 'r') as file:
    mainFolder = file.readline().strip()

# Discover available sensors
realTime_dir = os.path.join(mainFolder, "outResults", "realTime")

available_sensors = sorted([
    int(d.name.split('_')[1])
    for d in os.scandir(realTime_dir)
    if d.is_dir() and d.name.startswith("sensor_") and d.name.split('_')[1].isdigit()
])

if not available_sensors:
    raise RuntimeError(f"No sensor_* folders found in {realTime_dir}")

# Auto-select if only one sensor exists
if len(available_sensors) == 1:
    sensorID = available_sensors[0]
    print(f"[INFO] Only one sensor found → auto-selected sensor {sensorID}")
else:
    print("Available sensors:", available_sensors)
    while True:
        try:
            sensorID = int(input("Enter sensorID: ").strip())
            if sensorID in available_sensors:
                break
            else:
                print(f"Sensor {sensorID} not found. Choose from {available_sensors}")
        except ValueError:
            print("Please enter a valid integer sensorID")

# NEW sensor folder structure
sensor_dir = os.path.join(realTime_dir, f"sensor_{sensorID}")
dataFolder = os.path.join(sensor_dir, "Data")
jsonFolder = os.path.join(sensor_dir, "Events_History_Data")

# Base thermal dataset
base_dataset_folder = os.path.join(
    mainFolder, 'outResults', 'Datasets', 'CNN_base_theraml_dataset_wo_similarities'
)

# Required CSV (partitioned or legacy single file)
import display_utils
allEventsFilePath = os.path.join(dataFolder, "documentedEvents.csv")  # legacy reference


# head/tail crop
head_margin = 5
tail_margin = 15
skipFrames = 1

similarity_threshold = 16
remove_cnn_similarities = True
remove_xgboost_similarities = False

print()
if remove_cnn_similarities:
    print('[INFO] Remove CNN similar images is On')
if remove_xgboost_similarities:
    print('[INFO] Remove XGBoost similar rows is On')
time.sleep(0.1)

# Crop-size gate — same keys the real-time pipeline uses (config.yml),
# so dataset filtering matches what was sent to the classifier at runtime.
from config_loader import load_config
_cfg = load_config()
min_dim_width = int(_cfg.min_dim_width)
min_dim_height = int(_cfg.min_dim_height)
max_dim = int(_cfg.max_dim)
min_dim = (min_dim_width, min_dim_height)

# load df (from partitions or legacy single file)
df = display_utils.load_events_csv(dataFolder)
if df.empty:
    raise FileNotFoundError(f"Cannot find documentedEvents in: {dataFolder}")
# Exclude re-ID events (combined chain events) from training
if 'Is ReID Event' in df.columns:
    df = df[df['Is ReID Event'].fillna(0) != 1]

unique_user_labels = df['User Class'].unique().tolist()
unique_user_labels = [label for label in unique_user_labels if label is not np.nan]
if 'Ambiguous' in unique_user_labels:
    unique_user_labels.remove('Ambiguous')

# NEW paths under sensor_dir (no Ch_)
temp_images_folder = os.path.join(sensor_dir, 'temp_Images')
datasetFolder = os.path.join(sensor_dir, 'Dataset')
source_images_folder = os.path.join(sensor_dir, 'Images')  # must exist in new structure

for label in unique_user_labels:
    folderPath = os.path.join(temp_images_folder, label)
    create_or_clear_directory(folderPath)

events_folders = [f.path for f in os.scandir(source_images_folder) if f.is_dir()]
folder_map = {os.path.basename(os.path.normpath(path)): path for path in events_folders}

image_hashes = {}
dfs = []  # single sensor now

for row_index, row in tqdm(df.iterrows(), total=len(df), desc=f"Preparing dataset (sensor {sensorID})", unit="rows"):
    object_ID = str(row['Object ID'])
    event_path = folder_map.get(object_ID)

    user_label = df.at[row_index, 'User Class']

    if user_label not in image_hashes:
        image_hashes[user_label] = {}

    if (user_label is not np.nan) and (user_label != 'Ambiguous'):

        if event_path is not None:

            target_path = os.path.join(temp_images_folder, user_label, object_ID)

            if remove_cnn_similarities:

                os.makedirs(target_path, exist_ok=True)

                existing_hashes = list(image_hashes[user_label].keys())

                for img_name in os.listdir(event_path):
                    if img_name.endswith(('.png', '.jpg')):
                        img_path = os.path.join(event_path, img_name)
                        if not os.path.isfile(img_path):
                            continue

                        img_hash = calculate_perceptual_hash(img_path)

                        if existing_hashes:
                            xor = np.bitwise_xor(existing_hashes, img_hash)
                            distances = np.unpackbits(xor.view(np.uint8)).reshape(xor.size, -1).sum(axis=1)
                            if np.any(distances < similarity_threshold):
                                os.remove(img_path)
                                continue

                        shutil.copy(img_path, os.path.join(target_path, img_name))
                        image_hashes[user_label][img_hash] = img_path
                        existing_hashes.append(img_hash)

            else:
                shutil.copytree(event_path, target_path, dirs_exist_ok=True)

            dims_file = os.path.join(event_path, 'image_dims.csv')
            image_dims = {}

            if not os.path.exists(dims_file):
                print(f"Dimensions file not found: {dims_file}")
                continue

            with open(dims_file, 'r') as f:
                reader = csv.DictReader(f)
                for rr in reader:
                    image_dims[rr['image_name']] = (int(rr['cropped_height']), int(rr['cropped_width']))

            for img in os.listdir(target_path):
                if img in image_dims:
                    cropped_height, cropped_width = image_dims[img]
                    if not (min_dim_width <= cropped_width <= max_dim and min_dim_height <= cropped_height <= max_dim):
                        img_path = os.path.join(target_path, img)
                        os.remove(img_path)
                else:
                    print(f"Image {img} not found in dimensions file.")

        # JSON per object (no channel)
        jsonFilePath = os.path.join(jsonFolder, f"{object_ID}.json")

        if jsonFilePath is not None:
            with open(jsonFilePath, 'r') as file:
                loaded_data = json.load(file)

            bbox = loaded_data["path_history"]['bbox']
            cX = [int((x1 + x2) / 2) for x1, y1, x2, y2, _ in bbox]
            cY = [int((y1 + y2) / 2) for x1, y1, x2, y2, _ in bbox]

            loaded_data['path_history']['cX'] = cX
            loaded_data['path_history']['cY'] = cY

            loaded_data['path_history']['instantaneous_vX'] = loaded_data["path_history"]['instantaneous_velocity'][0]
            loaded_data['path_history']['instantaneous_vY'] = loaded_data["path_history"]['instantaneous_velocity'][1]

            path_history = loaded_data['path_history']
            path_history.pop('bbox', None)
            path_history.pop('instantaneous_velocity', None)
            path_history.pop('detector', None)
            path_history.pop('class', None)
            path_history.pop('inference_frames', None)

            df_events_features_history = pd.DataFrame.from_dict(path_history)
            df_events_features_history['User Class'] = user_label

            dfs.append(df_events_features_history)

# motion features DF
df_events_features = pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()

if remove_xgboost_similarities and not df_events_features.empty:
    df_events_features = remove_duplicates(df_events_features)

if not df_events_features.empty:
    class_counts = df_events_features["User Class"].value_counts()
    print()
    print("XGBoost class counts in the dataset:")
    print(class_counts)
    print(f'Num of rows in motion xgboost dataset, sensor {sensorID} : {len(df_events_features)}')
    print()

# Create dataset split
test_size = 0.2
train_info_dict, test_info_dict = create_dataset(
    original_dataset_path=temp_images_folder,
    new_dataset_path=datasetFolder,
    test_size=test_size,
    skipFrames=skipFrames,
    head_margin=head_margin,
    tail_margin=tail_margin,
    sensor_id=sensorID
)

# save motion csv into dataset folder
savePath = os.path.join(datasetFolder, 'motion_modality.csv')
if not df_events_features.empty:
    df_events_features.to_csv(savePath, index=False)

time.sleep(0.1)
print_results_table(train_info_dict, test_info_dict, datasetFolder, min_dim, max_dim, head_margin, tail_margin,
                    header="After train/test split")

# Merge all FLIR base images into training only (they have no event/motion data for fusion evaluation)
if os.path.isdir(base_dataset_folder):
    train_dest = os.path.join(datasetFolder, 'train')
    for split_folder in ('train', 'test'):
        src = os.path.join(base_dataset_folder, split_folder)
        if os.path.isdir(src):
            shutil.copytree(src, train_dest, dirs_exist_ok=True)
    update_info_dict_counts(train_info_dict)
    print_results_table(train_info_dict, test_info_dict, datasetFolder, min_dim, max_dim, head_margin, tail_margin,
                        header="After merging FLIR base dataset (train only)")

# Balance classes by augmenting underrepresented classes to match the largest class
balance_dataset_with_augmentation(train_info_dict)
print_results_table(train_info_dict, test_info_dict, datasetFolder, min_dim, max_dim, head_margin, tail_margin,
                    header="After augmentation (class balancing)")

# copy dataset to repo (unchanged logic; just paths)
while True:
    copy_dataset_option = input('Copy dataset to datasets repository (better to document dataset after training '
                                'and evaluate test results) - y/n?')

    if copy_dataset_option == 'y':

        source_folder = datasetFolder
        dest_base_folder = os.path.join(mainFolder, 'outResults', 'Datasets')
        current_datetime = datetime.now().strftime("%d_%m_%Y__%H_%M")
        user_postfix = input("Enter a postfix for the folder name: ")

        channel_folder = f"sensor_{sensorID}"  # keep a useful folder name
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
                shutil.copytree(source_item, dest_item, dirs_exist_ok=True)
            else:
                shutil.copy2(source_item, dest_item)

        print(f"Dataset has been copied to '{dest_folder}'")
        break

    elif copy_dataset_option == 'n':
        break

# cleanup (sensor-based)
shutil.rmtree(os.path.join(sensor_dir, 'temp_Images'), ignore_errors=True)
