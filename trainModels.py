import warnings
warnings.filterwarnings("ignore", message="The value of the smallest subnormal")

import json
import shutil
import pickle
import sys
import cv2

from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix

from tabulate import tabulate

import numpy as np

import os
import re

import matplotlib.pyplot as plt

from collections import defaultdict, Counter

from xgboost_train import train as train_motion_modality

from datetime import datetime
from tqdm import tqdm

import time
from utils import read_config


def evaluate_majority_voting(
        filenames,
        predicted_labels,
        true_labels,
        class_indices,
):
    """
    Evaluate model performance using majority voting per object ID.
    """
    object_predictions = defaultdict(list)
    object_true_labels = {}

    for filename, predicted_label, true_label in zip(filenames, predicted_labels, true_labels):
        base_name = os.path.basename(filename)
        if not base_name or not base_name[0].isdigit():
            continue
        object_id = base_name.split('_')[0]
        object_predictions[object_id].append(predicted_label)
        if object_id not in object_true_labels:
            object_true_labels[object_id] = true_label

    majority_voting_results = {}
    for object_id, preds in object_predictions.items():
        majority_label = Counter(preds).most_common(1)[0][0]
        true_label = object_true_labels[object_id]
        majority_voting_results[object_id] = {
            'majority_label': majority_label,
            'true_label': true_label,
            'correct': majority_label == true_label
        }

    object_ids = list(majority_voting_results.keys())
    true_labels = [majority_voting_results[object_id]['true_label'] for object_id in object_ids]
    majority_labels = [majority_voting_results[object_id]['majority_label'] for object_id in object_ids]

    all_labels = list(class_indices.values())
    all_label_names = list(class_indices.keys())

    report = classification_report(
        true_labels,
        majority_labels,
        labels=all_labels,
        target_names=all_label_names,
        zero_division=0
    )

    conf_matrix = confusion_matrix(
        true_labels,
        majority_labels,
        labels=all_labels
    )

    return conf_matrix, report


def thermal_augmentation_func(image, contrastScale_range, contrastFlip_probability, offset_range,
                              blur_range, noiseSTD_range):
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


def extract_ch_from_string(input_string):
    match = re.search(r'\d+', input_string)
    if match:
        return int(match.group())
    else:
        return None


def calculate_class_weights(train_folder_path):
    if not os.path.isdir(train_folder_path):
        return None, None

    class_counts = {}
    for class_label in os.listdir(train_folder_path):
        class_path = os.path.join(train_folder_path, class_label)
        if os.path.isdir(class_path):
            num_files = len(os.listdir(class_path))
            class_counts[class_label] = num_files

    total_samples = sum(class_counts.values())
    class_weights = {
        class_label: total_samples / (len(class_counts) * count if count != 0 else 1)
        for class_label, count in class_counts.items()
    }

    return class_counts, class_weights


# Define your custom loss function with class weights
def weighted_categorical_crossentropy(weights):
    # K is imported later (lazy import) exactly like your original script behavior.
    weights = K.variable(np.array(list(weights.values())))

    def loss(y_true, y_pred):
        y_pred /= K.sum(y_pred, axis=-1, keepdims=True)
        y_pred = K.clip(y_pred, K.epsilon(), 1 - K.epsilon())
        loss = y_true * K.log(y_pred) * weights
        loss = -K.sum(loss, -1)
        return loss

    return loss


# ---------------- MAIN ----------------
startRunTime = time.time()

with open('num_CNN_features.json', 'r') as file:
    config = json.load(file)
    num_CNN_features = config["num_CNN_features"]

with open('basePath.txt', 'r') as file:
    mainFolder = file.readline().strip()

# NEW: discover/select sensor
realTime_dir = os.path.join(mainFolder, "outResults", "realTime")
available_sensors = sorted([
    int(d.name.split('_')[1])
    for d in os.scandir(realTime_dir)
    if d.is_dir() and d.name.startswith("sensor_") and d.name.split('_')[1].isdigit()
])

if not available_sensors:
    raise RuntimeError(f"No sensor_* folders found in {realTime_dir}")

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
            print(f"Sensor {sensorID} not found. Choose from {available_sensors}")
        except ValueError:
            print("Please enter a valid integer sensorID")

# NEW: sensor-based paths
sensor_dir = os.path.join(realTime_dir, f"sensor_{sensorID}")
datasetFolder = os.path.join(sensor_dir, "Dataset")
modelsFolder = os.path.join(sensor_dir, "Models")

if not os.path.isdir(datasetFolder):
    raise FileNotFoundError(f"Cannot find Dataset folder at: {datasetFolder}")

# Keep original behavior: wipe the *training output* models folder under realTime/sensor_*/Models
continue_training = False
try:
    shutil.rmtree(modelsFolder)
except FileNotFoundError:
    os.makedirs(modelsFolder, exist_ok=True)

# Single "channel name" placeholder for compatibility
ch = f"sensor_{sensorID}"
ch_num = sensorID

# Train/test folders are directly under Dataset now
trainFolder = os.path.join(datasetFolder, "train")
testFolder = os.path.join(datasetFolder, "test")

testMisclassifiedFolder = os.path.join(datasetFolder, "misclassified_from_test_set")
train_augmented_images_folder = os.path.join(datasetFolder, "augmented_images_used_in_train")

modelFolder = os.path.join(modelsFolder, f"model_{ch}")  # e.g. model_sensor_3

# Prepare output folders
try:
    shutil.rmtree(testMisclassifiedFolder)
except FileNotFoundError:
    pass
os.makedirs(testMisclassifiedFolder, exist_ok=True)

try:
    shutil.rmtree(train_augmented_images_folder)
except FileNotFoundError:
    pass
os.makedirs(train_augmented_images_folder, exist_ok=True)

with open(os.path.join(train_augmented_images_folder, 'How to see augmented images.txt'), 'w') as file:
    file.write('Set \'save_train_augmented_images = True\' in trainImageClassificationModel.py\n')
    file.write('This would perform 1 epoch of the training and save the augmented/preprocess images to this folder.\n'
               'This is not full training, but intended only to examine the augmented images input to the training.')

# Load shared test objectIDs (created by buildDatasets.py) so XGBoost uses the same split as CNN
test_objects_path = os.path.join(datasetFolder, 'test_objects.json')
if os.path.exists(test_objects_path):
    with open(test_objects_path, 'r') as f:
        test_object_ids = [int(oid) for oid in json.load(f)]
    print(f'[INFO] Using shared CNN/XGBoost split: {len(test_object_ids)} test objectIDs')
else:
    test_object_ids = None
    print('[Warning] test_objects.json not found — XGBoost will use its own random split. '
          'Re-run buildDatasets.py to create a shared split.')

# XGBoost training: motion_modality.csv lives in datasetFolder now (created by your dataset builder)
motion_modality_folder = datasetFolder
train_motion_modality(motion_modality_folder, ch, modelFolder, test_object_ids)

class_counts, class_weights = calculate_class_weights(trainFolder)
if class_counts is None:
    skip_CNN_training = True
else:
    print('Dataset: ', ch)
    print("Class Counts:", class_counts)
    print("Class Weights:", class_weights)
    print(f'{num_CNN_features} neurons in last dense layer.')
    skip_CNN_training = False

    # Auto-detect existing model for continue training
    existing_model_path = os.path.join(mainFolder, 'outResults', 'Models', f"model_{ch}")
    if os.path.exists(existing_model_path):
        continue_training = True
        print(f'[INFO] Found existing model at {existing_model_path} — will continue training from it.')
    else:
        print('[INFO] No existing model found — training from scratch.')

labels = {}
full_events_confusion_table = {}
full_events_report = {}

config = read_config('imageResizeValue.txt')
resize = int(config.get('resize'))
image_resize = (resize, resize)

ImageDataGenerator_loaded = False

if not skip_CNN_training:

    if not ImageDataGenerator_loaded:
        ImageDataGenerator_loaded = True
        from keras.preprocessing.image import ImageDataGenerator
        from keras.models import Sequential
        from keras.layers import Conv2D, MaxPooling2D
        from keras.layers import Activation, Dropout, Flatten, Dense
        from keras.callbacks import EarlyStopping, ModelCheckpoint
        from keras.models import load_model
        from keras.models import Model
        from tensorflow.python.compiler.tensorrt import trt_convert as trt
        from keras import backend as K

        from tensorflow.python.eager.polymorphic_function import atomic_function

        # bypass tensorflow del function, because when script ends the atomic_function.AtomicFunction.__del__ returns error.
        def safe_del(self):
            try:
                if self._generated_graph:
                    atomic_function.func_graph_module.dismantle_func_graph(self._generated_graph)

                key = (self._bound_context.function_scope_id, self.name)
                if key in atomic_function.RUNTIME_FUNCTION_REFS:
                    atomic_function.RUNTIME_FUNCTION_REFS[key] -= 1
                    if atomic_function.RUNTIME_FUNCTION_REFS[key] < 0:
                        raise RuntimeError(
                            f"AtomicFunction Refcounting for {self.name} is invalid."
                        )
                    if atomic_function.RUNTIME_FUNCTION_REFS[key] == 0:
                        try:
                            self._bound_context.remove_function(self.name)
                            atomic_function.RUNTIME_FUNCTION_REFS.pop(key)
                        except (TypeError, AttributeError):
                            pass
            except Exception:
                pass

        atomic_function.AtomicFunction.__del__ = safe_del

    num_classes = len([f for f in os.listdir(trainFolder) if os.path.isdir(os.path.join(trainFolder, f))])

    save_train_augmented_images = False

    if save_train_augmented_images:
        augmented_images_path = train_augmented_images_folder
        numOfEpochs = 1
    else:
        augmented_images_path = None
        numOfEpochs = 100

    train_datagen = ImageDataGenerator(
        rescale=1. / 255,
        zoom_range=0.2,
        horizontal_flip=True,
        # preprocessing_function=custom_augmentation
    )

    train_generator = train_datagen.flow_from_directory(
        trainFolder,
        target_size=image_resize,
        color_mode='grayscale',
        interpolation='nearest',
        batch_size=32,
        class_mode='categorical',
        shuffle=True,
        save_to_dir=augmented_images_path
    )

    test_datagen = ImageDataGenerator(rescale=1. / 255)

    test_generator = test_datagen.flow_from_directory(
        testFolder,
        target_size=image_resize,
        color_mode='grayscale',
        interpolation='nearest',
        batch_size=32,
        class_mode='categorical',
        shuffle=False
    )

    if continue_training:
        # Pull the older model from the *global inference models repository* (different place than training output).
        model = load_model(existing_model_path,
                           custom_objects={'loss': weighted_categorical_crossentropy(class_weights)})

        # Check architecture compatibility (features layer size and num classes)
        model_features = model.layers[-2].units
        model_outputs = model.layers[-1].output_shape[-1]
        if model_features != num_CNN_features or model_outputs != num_classes:
            print(f'[INFO] Existing model incompatible (features={model_features} vs {num_CNN_features}, '
                  f'classes={model_outputs} vs {num_classes}) — training from scratch.')
            continue_training = False
        else:
            # Remove the features output, so we can continue with the training
            model = Model(inputs=model.input, outputs=model.layers[-1].output)
            patience = 3

    if not continue_training:
        model = Sequential()
        model.add(Conv2D(32, (3, 3), activation='relu', input_shape=(image_resize[0], image_resize[1], 1)))
        model.add(MaxPooling2D((2, 2)))
        model.add(Conv2D(64, (3, 3), activation='relu'))
        model.add(MaxPooling2D((2, 2)))
        model.add(Conv2D(128, (3, 3), activation='relu'))
        model.add(MaxPooling2D((2, 2)))
        model.add(Flatten())
        model.add(Dense(num_CNN_features, activation='relu'))
        model.add(Dense(num_classes, activation='softmax'))

        patience = 5

    model.compile(
        optimizer='adam',
        loss=weighted_categorical_crossentropy(class_weights),
        metrics=['accuracy']
    )

    print('Perform fit for', ch)

    early_stopping = EarlyStopping(monitor='loss', patience=patience, restore_best_weights=True)
    try:
        history = model.fit(train_generator, epochs=numOfEpochs, callbacks=[early_stopping])
    except KeyboardInterrupt:
        print('\nTraining terminated by user')

    plt.ion()
    fig = plt.figure()
    ax = fig.add_subplot(111)
    ax.plot(history.history['loss'], label='Training Loss')
    ax.set_title(f'Training Loss vs. Epoch ({ch})')
    ax.set_xlabel('Epoch')
    ax.legend()
    fig.canvas.draw()
    fig.canvas.flush_events()

    labels_map = train_generator.class_indices
    labels_map = {v: k for k, v in labels_map.items()}
    labels[ch_num] = labels_map

    model_new_view = Model(inputs=model.input, outputs=[model.layers[-2].output, model.output])
    model_new_view.save(modelFolder)

    loss_plot_path = os.path.join(modelFolder, 'lossVsEpochs.png')
    plt.savefig(loss_plot_path)

    labels_map_path = os.path.join(modelFolder, 'cnn_labels.json')
    with open(labels_map_path, 'w') as json_file:
        json.dump(labels[ch_num], json_file)

    image_resize_path = os.path.join(modelFolder, 'image_resize.pkl')
    with open(image_resize_path, 'wb') as file:
        pickle.dump(image_resize, file)

    with open(os.path.join(modelFolder, 'num_CNN_features.json'), 'w') as json_file:
        json.dump({"num_CNN_features": num_CNN_features}, json_file)

    features, predictions = model_new_view.predict(test_generator)
    predicted_labels = np.argmax(predictions, axis=1)
    true_labels = test_generator.classes

    filenames = test_generator.filenames

    full_events_conf_matrix, full_events_report[ch] = evaluate_majority_voting(
        filenames, predicted_labels, true_labels, test_generator.class_indices
    )

    classConfidence = 0.2
    predicted_labels_confident = np.max(predictions, axis=1) >= classConfidence
    predicted_labels_unknown = np.where(~predicted_labels_confident, -1, predicted_labels)

    correctly_classified = (predicted_labels_unknown == true_labels)
    misclassified_indices = np.where(~correctly_classified)[0]

    true_misclassified_labels = [labels_map[i] for i in true_labels[misclassified_indices]]
    predicted_misclassified_labels = [labels_map[i] for i in predicted_labels[misclassified_indices]]
    misclassified_filenames = [test_generator.filenames[i] for i in misclassified_indices]
    misclassified_unknown = [~predicted_labels_confident[i] for i in misclassified_indices]

    for filename, true_label, predicted_label, is_unknown in zip(
            misclassified_filenames, true_misclassified_labels, predicted_misclassified_labels, misclassified_unknown
    ):
        base_filename = os.path.basename(filename)
        source_path = os.path.join(testFolder, filename)

        if is_unknown:
            predicted_label = 'Unknown'

        destination_filename = f"{os.path.splitext(base_filename)[0]}___True_{true_label}___Predicted_{predicted_label}{os.path.splitext(base_filename)[1]}"
        destination_path = os.path.join(testMisclassifiedFolder, destination_filename)
        shutil.copy2(source_path, destination_path)

    # Reports
    class_labels = [labels_map[i] for i in range(len(labels_map))]

    print(f'\n--- Sensor {sensorID} CNN Classification Report (per-event) ---')
    print(full_events_report[ch])

    column_headers = ['True \\ Predicted'] + [f'(P) {label}' for label in class_labels]
    full_events_confusion_table[ch] = tabulate(
        full_events_conf_matrix,
        headers=column_headers,
        showindex=[f'(T) {label}' for label in class_labels],
        tablefmt='grid'
    )
    print(f'--- Sensor {sensorID} CNN Confusion Matrix (per-event) ---')
    print(full_events_confusion_table[ch])

    classification_report_path = os.path.join(modelFolder, 'classification_report.txt')
    with open(classification_report_path, "w") as results_file_to_write:
        results_file_to_write.write(f'\n--- Sensor {sensorID} CNN Classification Report (per-event) ---\n')
        results_file_to_write.write(str(full_events_report[ch]))
        results_file_to_write.write(f'\n\n--- Sensor {sensorID} CNN Confusion Matrix (per-event) ---\n')
        results_file_to_write.write(str(full_events_confusion_table[ch]))

    # keep same "copy report near dataset" behavior
    shutil.copy2(classification_report_path, datasetFolder)

    # ============================================================
    # Fusion Evaluation: CNN + XGBoost
    # ============================================================
    import pandas as pd
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_predict

    xgb_model_path = os.path.join(modelFolder, 'xgboost_multi_class_model.pkl')
    xgb_labels_file = os.path.join(modelFolder, 'xgboost_labels.json')

    if os.path.exists(xgb_model_path) and os.path.exists(xgb_labels_file):
        print('\n' + '=' * 60)
        print('FUSION EVALUATION: CNN + XGBoost (per-event)')
        print('=' * 60)

        # 1. Aggregate CNN softmax predictions per objectID (skip base thermal images)
        object_cnn_probs = defaultdict(list)
        object_true_class = {}
        for i, fname in enumerate(filenames):
            base_name = os.path.basename(fname)
            if not base_name or not base_name[0].isdigit():
                continue
            obj_id = base_name.split('_')[0]
            object_cnn_probs[obj_id].append(predictions[i])
            if obj_id not in object_true_class:
                object_true_class[obj_id] = true_labels[i]

        object_cnn_avg = {oid: np.mean(p, axis=0) for oid, p in object_cnn_probs.items()}

        # 2. Load XGBoost multiclass model
        with open(xgb_model_path, 'rb') as f:
            xgb_clf = pickle.load(f)
        booster = xgb_clf.get_booster()
        booster.set_param({'device': 'cpu'})

        with open(xgb_labels_file, 'r') as f:
            xgb_label_map = {int(k): v for k, v in json.load(f).items()}

        # Align XGBoost class order to CNN class order
        cnn_name_to_idx = {v: k for k, v in labels_map.items()}
        xgb_to_cnn = {xi: cnn_name_to_idx[name] for xi, name in xgb_label_map.items() if name in cnn_name_to_idx}
        n_classes = len(labels_map)

        # 3. Run XGBoost on motion features for each test objectID
        motion_df = pd.read_csv(os.path.join(motion_modality_folder, 'motion_modality.csv'))
        xgb_features = ['vX', 'vY', 'stdX', 'stdY', 'path_length', 'aspectRatio',
                         'vSTD', 'lifeTime', 'sqrt_area']

        object_xgb_probs = {}
        for obj_id in object_cnn_avg:
            obj_rows = motion_df[motion_df['objectID'] == int(obj_id)]
            if len(obj_rows) == 0:
                continue
            xgb_probs_raw = xgb_clf.predict_proba(obj_rows[xgb_features].values)
            avg_raw = np.mean(xgb_probs_raw, axis=0)
            aligned = np.zeros(n_classes)
            for xi, ci in xgb_to_cnn.items():
                aligned[ci] = avg_raw[xi]
            object_xgb_probs[obj_id] = aligned

        # 4. Build fusion arrays (only events with both modalities)
        common_ids = sorted(set(object_cnn_avg) & set(object_xgb_probs))
        print(f'Events with both CNN and XGBoost data: {len(common_ids)} / {len(object_cnn_avg)}')

        cnn_arr, xgb_arr, y_arr = [], [], []
        for oid in common_ids:
            cnn_arr.append(object_cnn_avg[oid])
            xgb_arr.append(object_xgb_probs[oid])
            y_arr.append(object_true_class[oid])

        cnn_arr = np.array(cnn_arr)
        xgb_arr = np.array(xgb_arr)
        y_arr = np.array(y_arr)
        class_names = [labels_map[i] for i in range(n_classes)]

        # 5. Train and evaluate fusion model
        X_fusion = np.hstack([cnn_arr, xgb_arr])
        min_class_count = min(Counter(y_arr).values())
        n_folds = min(5, min_class_count)

        if n_folds >= 2:
            fusion_clf = LogisticRegression(max_iter=1000)
            fusion_preds = cross_val_predict(fusion_clf, X_fusion, y_arr, cv=n_folds)

            # Train final model on all data and save
            fusion_clf.fit(X_fusion, y_arr)
            with open(os.path.join(modelFolder, 'fusion_model.pkl'), 'wb') as f:
                pickle.dump(fusion_clf, f)
            fusion_meta = {'cnn_classes': labels_map, 'xgb_classes': xgb_label_map}
            with open(os.path.join(modelFolder, 'fusion_meta.json'), 'w') as f:
                json.dump(fusion_meta, f)
            print(f'Fusion model saved to {modelFolder}')

            # Report
            fusion_report = classification_report(y_arr, fusion_preds, target_names=class_names, zero_division=0)
            fusion_conf = confusion_matrix(y_arr, fusion_preds, labels=list(range(n_classes)))
            col_headers = ['True \\ Predicted'] + [f'(P) {c}' for c in class_names]
            fusion_table = tabulate(fusion_conf, headers=col_headers,
                                    showindex=[f'(T) {c}' for c in class_names], tablefmt='grid')

            header = f'--- Fusion ({n_folds}-fold CV, {len(common_ids)} events) ---'
            print(f'\n{header}')
            print(fusion_report)
            print(fusion_table)

            # Append fusion results to classification report
            with open(classification_report_path, "a") as f:
                f.write(f'\n\n{header}\n')
                f.write(fusion_report)
                f.write(f'\n{fusion_table}\n')
        else:
            print(f'[Warning] Not enough data for fusion cross-validation (min class count={min_class_count})')
        shutil.copy2(classification_report_path, datasetFolder)

    # Convert model to TRT (new naming: model_sensor_<id>)
    # Note: we convert only what exists in *this* training output folder.
    for model_name in os.listdir(modelsFolder):
        if not re.match(r'model_sensor_\d+', model_name):
            continue

        modelPath = os.path.join(modelsFolder, model_name)
        trtPath = modelPath + '_trt'

        if os.path.exists(trtPath):
            shutil.rmtree(trtPath)
        os.makedirs(trtPath, exist_ok=True)

        converter = trt.TrtGraphConverterV2(input_saved_model_dir=modelPath)
        trt_model = converter.convert()
        converter.save(trtPath)

        shutil.copy('classes.json', trtPath)

        labels_map_path = os.path.join(trtPath, 'cnn_labels.json')
        with open(labels_map_path, 'w') as json_file:
            json.dump(labels[ch_num], json_file)

        image_resize_path = os.path.join(trtPath, 'image_resize.pkl')
        with open(image_resize_path, 'wb') as file:
            pickle.dump(image_resize, file)

        print(f'TensorRT model saved to: {trtPath}')

    print('[INFO] Misclassified images from the test set where saved in dataset folder.')

endRunTime = time.time()
elapsed_time_minutes = (endRunTime - startRunTime) / 60
print(f"Training time: {elapsed_time_minutes:.0f} minutes")

# Copy models to inference models repo (UNCHANGED intent)
while True:
    x = input('Copy models to models folder for inference (overwriting existing files only). (y/n)? ')
    if x == 'n':
        break
    elif x == 'y':
        dest_folder = os.path.join(mainFolder, 'outResults', 'Models')
        os.makedirs(dest_folder, exist_ok=True)

        for model_name in os.listdir(modelsFolder):
            src_path = os.path.join(modelsFolder, model_name)
            dest_path = os.path.join(dest_folder, model_name)

            if os.path.isdir(src_path):
                os.makedirs(dest_path, exist_ok=True)
                for root, dirs, files in os.walk(src_path):
                    rel_path = os.path.relpath(root, src_path)
                    dest_subfolder = os.path.join(dest_path, rel_path)
                    os.makedirs(dest_subfolder, exist_ok=True)
                    for file in files:
                        shutil.copy2(os.path.join(root, file), os.path.join(dest_subfolder, file))
            else:
                shutil.copy2(src_path, dest_path)
        break

# Copy dataset to datasets repository (NOW ONCE PER SENSOR DATASET)
while True:
    copy_dataset_option = input(f'Copy sensor_{sensorID} dataset to datasets repository (y/n)?')
    if copy_dataset_option == 'y':
        source_folder = datasetFolder
        dest_base_folder = os.path.join(mainFolder, 'outResults', 'Datasets')
        current_datetime = datetime.now().strftime("%d_%m_%Y__%H_%M")
        user_postfix = input("Enter a postfix for the folder name: ")

        channel_folder = f"sensor_{sensorID}"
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
