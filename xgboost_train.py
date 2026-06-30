import os
import pickle

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from tqdm import tqdm
import time
import numpy as np
from xgboost import XGBClassifier
from sklearn.preprocessing import LabelEncoder

from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix
from tabulate import tabulate
from sklearn.metrics import recall_score
import sys
import json

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score


def plot_recall_vs_lifetime(y_true, y_pred, lifeTime, header, num_bins=10):
    """
    Plots Recall vs. Lifetime by binning the lifeTime and calculating recall for each class in each bin.

    Parameters:
    - y_true: Ground truth labels
    - y_pred: Predicted labels
    - lifeTime: Corresponding lifeTime values for each sample
    - header: Plot title header
    - num_bins: Number of bins for lifetime
    """
    # Create a DataFrame for easier manipulation
    df = pd.DataFrame({
        'y_true': y_true,
        'y_pred': y_pred,
        'lifeTime': lifeTime
    })

    # Define the number of bins or bin edges
    df['lifeTime_bin'] = pd.qcut(df['lifeTime'], q=num_bins, duplicates='drop')

    # Unique classes in y_true
    unique_classes = sorted(df['y_true'].unique())

    # Dictionary to store recall values per class per bin
    recall_per_bin = {cls: [] for cls in unique_classes}
    bin_labels = []

    # Iterate over each bin
    for bin_interval, group in df.groupby('lifeTime_bin', observed=True):
        if len(group) == 0:
            continue

        bin_labels.append(str(bin_interval))

        # Calculate recall for each class
        for cls in unique_classes:
            # Filter the ground truth and predicted values for the current class
            y_true_bin = (group['y_true'] == cls).astype(int)
            y_pred_bin = (group['y_pred'] == cls).astype(int)

            # Calculate recall
            recall = recall_score(y_true_bin, y_pred_bin, zero_division=0)
            recall_per_bin[cls].append(recall)

    # Plotting
    plt.figure(figsize=(12, 6))
    for cls, recalls in recall_per_bin.items():
        sns.lineplot(x=bin_labels, y=recalls, marker='o', label=f'Class {cls}')

    plt.xticks(rotation=90)
    plt.xlabel('Lifetime Bins [sec]')
    plt.ylabel('Recall')
    plt.title(f'Recall vs. Events Lifetime ({header})')
    plt.legend(title='Class')
    plt.tight_layout()
    plt.show(block=False)
    plt.pause(0.5)


def generate_report(y_test, y_pred, header, modelFolder, background_min_threshold):
    class_report = classification_report(y_test, y_pred, zero_division=0)
    print(f'--- XGBoost {header} classification report ---')
    if background_min_threshold is not None:
        print(f'Background minimum detection threhold = {background_min_threshold}')
    print(class_report)

    conf_matrix = confusion_matrix(y_test, y_pred)
    class_labels = np.unique(np.concatenate([y_test, y_pred]))

    column_headers = ['True \\ Predicted'] + [f'(P) {label}' for label in class_labels]
    confusion_table = tabulate(conf_matrix, headers=column_headers,
                               showindex=[f'(T) {label}' for label in class_labels], tablefmt='grid')
    print(f'--- XGBoost {header} Confusion Matrix ---')
    if background_min_threshold is not None:
        print(f'Background minimum detection threhold = {background_min_threshold}')
    print(confusion_table)

    # Save the results to the file
    results_file_path = os.path.join(modelFolder, f'motion_modality_xgboost_{header}_results.txt')
    with open(results_file_path, 'w') as file:
        file.write(f'--- XGBoost {header} classification report ---\n')
        file.write(class_report + '\n\n')
        file.write(f'--- XGBoost {header} Confusion Matrix ---\n')
        file.write(confusion_table + '\n')


def prepare_data_and_train(data, featrues, true_label_column, test_object_ids=None):
    # Extract features and true labels
    X = data[['objectID'] + featrues]
    y = data[[true_label_column, 'objectID', 'lifeTime']]  # The life time is here for testing, to see the accuracy of the xgboost as the life time increases

    label_encoder = LabelEncoder()

    if test_object_ids is not None:
        # Use the same train/test split as the CNN (shared split prevents data leakage in fusion)
        test_obj_set = set(test_object_ids)
        train_mask = ~X['objectID'].isin(test_obj_set)
    else:
        # Fallback: split by objectID so all frames of an object go entirely to train OR test
        unique_objects = data[['objectID', true_label_column]].drop_duplicates('objectID')
        train_obj, test_obj = train_test_split(
            unique_objects['objectID'],
            test_size=0.2,
            stratify=unique_objects[true_label_column]
        )
        train_mask = X['objectID'].isin(train_obj)

    X_selected_train = X[train_mask]
    X_selected_test = X[~train_mask]
    y_selected_train = y[train_mask]
    y_selected_test = y[~train_mask]

    X_train = X_selected_train.drop(columns=['objectID']).values
    X_test = X_selected_test.drop(columns=['objectID']).values
    test_object_ids_arr = X_selected_test['objectID'].values

    y_train = y_selected_train.drop(columns=['objectID', 'lifeTime']).values.flatten()
    y_test = y_selected_test.drop(columns=['objectID', 'lifeTime']).values.flatten()

    y_train_encoded = label_encoder.fit_transform(y_train)

    # Retain lifeTime for the test set
    lifeTime_test = y_selected_test['lifeTime'].values

    # Train an Extreme Gradient Boosting classifier
    clf = XGBClassifier(device='cpu')
    clf.fit(X_train, y_train_encoded)

    return clf, y_test, X_test, label_encoder, lifeTime_test, test_object_ids_arr


def train(folder, ch, modelFolder, test_object_ids=None):
    if not os.path.exists(modelFolder):
        os.makedirs(modelFolder)

    file_path = os.path.join(folder, 'motion_modality.csv')

    # Load the CSV file
    raw_data = pd.read_csv(file_path)

    print(f'Num of rows in motion xgboost dataset: {len(raw_data)}')

    true_label_column = 'User Class'

    # The order of the feature here should be the same as in the build_xgboost_inference_row function in
    # centroidtracker.py
    featrues = ['vX', 'vY', 'stdX', 'stdY', 'path_length', 'aspectRatio',
                'vSTD', 'lifeTime', 'sqrt_area']

    data = raw_data[~raw_data[true_label_column].isin(['Ambiguous', np.nan])].copy()
    # Exclude re-ID events if column exists
    if 'Is ReID Event' in data.columns:
        data = data[data['Is ReID Event'].fillna(0) != 1]

    clf_multi, y_test_multi, X_test_multi, label_encoder_multi, lifeTime_test, test_oids = prepare_data_and_train(
        data, featrues, true_label_column, test_object_ids)
    booster = clf_multi.get_booster()
    booster.set_param({'device': 'cpu'})
    multi_class_predictions = clf_multi.predict(X_test_multi)
    y_pred_frames = label_encoder_multi.inverse_transform(multi_class_predictions)

    # Aggregate to per-event via majority voting
    from collections import Counter, defaultdict
    obj_preds = defaultdict(list)
    obj_true = {}
    for oid, pred, true in zip(test_oids, y_pred_frames, y_test_multi):
        obj_preds[oid].append(pred)
        if oid not in obj_true:
            obj_true[oid] = true

    y_true_events = []
    y_pred_events = []
    for oid in obj_preds:
        y_true_events.append(obj_true[oid])
        y_pred_events.append(Counter(obj_preds[oid]).most_common(1)[0][0])

    y_true_events = np.array(y_true_events)
    y_pred_events = np.array(y_pred_events)
    generate_report(y_true_events, y_pred_events, 'multi_class', modelFolder, None)
    model_filename = os.path.join(modelFolder, 'xgboost_multi_class_model.pkl')
    # plot_recall_vs_lifetime(y_test_multi, y_pred, lifeTime_test, 'multiclass', num_bins=30)

    with open(model_filename, 'wb') as f:
        pickle.dump(clf_multi, f)

    labels_dict = {index: label for index, label in enumerate(label_encoder_multi.classes_)}
    labels_file_path = os.path.join(modelFolder, 'xgboost_labels.json')
    with open(labels_file_path, 'w') as json_file:
        json.dump(labels_dict, json_file)

    # Mask all values in 'true_label_column' that are not 'background' with 'valid'
    data[true_label_column] = data[true_label_column].mask(data[true_label_column] != 'Background', 'Valid')
    clf_binary, y_test_binary, X_test_binary, label_encoder_binary, lifeTime_test, _ = prepare_data_and_train(data,
                                                                                                              featrues,
                                                                                                              true_label_column,
                                                                                                              test_object_ids)
    # About the warning: https://github.com/dmlc/xgboost/issues/9594
    # We want the inference to be done on cpu (since it's faster for small data due to the overhead of loading it to the GPU memory)
    booster = clf_binary.get_booster()
    booster.set_param({'device': 'cpu'})
    probabilities = booster.inplace_predict(X_test_binary)

    background_min_threshold = 0.9  # TODO: consider lower this when cnn in enabled, since cnn also has background filtering

    threshold = 1 - background_min_threshold
    predictions = (probabilities > threshold).astype(int)

    # For faster inference might need to use other dedicated library for real time inference: https://medium.com/rapids-ai/rapids-forest-inference-library-prediction-at-100-million-rows-per-second-19558890bc35

    # In-place Prediction:
    # https://xgboost.readthedocs.io/en/stable/prediction.html
    # Traditionally XGBoost accepts only DMatrix for prediction, with wrappers like
    # scikit-learn interface the construction happens internally. We added support for in-place predict to bypass
    # the construction of DMatrix, which is slow and memory consuming. The new predict function has limited
    # features but is often sufficient for simple inference tasks. It accepts some commonly found data types in
    # Python like numpy.ndarray, scipy.sparse.csr_matrix and cudf.DataFrame instead of xgboost.DMatrix. You can
    # call xgboost.Booster.inplace_predict() to use it. Be aware that the output of in-place prediction depends
    # on input data type, when input is on GPU data output is cupy.ndarray, otherwise a numpy.ndarray is returned.

    y_pred = label_encoder_binary.inverse_transform(predictions)

    # plot_recall_vs_lifetime(y_test_binary, y_pred, lifeTime_test, 'binary class', num_bins=30)

    model_filename = os.path.join(modelFolder, 'xgboost_binary_class_model.pkl')
    with open(model_filename, 'wb') as f:
        pickle.dump(clf_binary, f)

    # Define the file path
    threshold_file = os.path.join(modelFolder, 'threshold.json')
    threshold_data = {"best_threshold": threshold}
    with open(threshold_file, "w") as file:
        json.dump(threshold_data, file)


if __name__ == '__main__':
    folder = '/home/eliran/Desktop/anomalyResults/outResults/realTime/Dataset/Ch_0'
    modelFolder = '/home/eliran/Desktop/anomalyResults/outResults/realTime/Models/Ch_0'
    train(folder, 'Ch_0', modelFolder)
    # user_input = input("Press any key to exit")
