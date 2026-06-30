import numpy
import pandas as pd
import glob
import os
from sklearn.metrics import classification_report, accuracy_score
import re

with open('basePath.txt', 'r') as file:
    mainFolder = file.readline().strip()

folderName = 'realTime'
resultsDir = os.path.join(mainFolder, 'outResults', folderName)
dataFolder = os.path.join(resultsDir, 'Data')

anomalyFilesPath = glob.glob(os.path.join(dataFolder, 'classificationTrainEvents*.csv'))

data_dict = {}
filePath_dict = {}
for anomalyFilePath in anomalyFilesPath:
    match = re.search(r'_Ch_(\d+)', anomalyFilePath)
    channel_number = match.group(1)
    data_dict[channel_number] = pd.read_csv(anomalyFilePath)
    filePath_dict[channel_number] = anomalyFilePath

for channel_number, file_path in filePath_dict.items():
    print(f"Metrics for Channel {channel_number}:\n{'=' * 40}")

    # Load the CSV file
    df = pd.read_csv(file_path)
    # Exclude re-ID events from evaluation
    if 'Is ReID Event' in df.columns:
        df = df[df['Is ReID Event'].fillna(0) != 1]

    df['Predicted Class'] = df['Predicted Class'].replace('Unknown', 'Background')

    # Drop rows with missing values in 'User Class' or 'Predicted Class'
    df = df.dropna(subset=['User Class', 'Predicted Class'])

    # Extract the true labels and predicted labels
    true_labels = df['User Class']
    predicted_labels = df['Predicted Class']

    # Get unique labels
    unique_labels = set(true_labels) | set(predicted_labels)

    # Compute and print per-class metrics
    class_report = classification_report(true_labels, predicted_labels, output_dict=True, labels=list(unique_labels), zero_division=numpy.nan)
    for label, metrics in class_report.items():
        if label in unique_labels:
            # Access the number of occurrences (support) per class
            support = metrics.get('support', 0)

            print(f"Class {label} Metrics ({int(support)} events):")
            print(f"  Precision: {metrics['precision']:.4f}")
            print(f"  Recall: {metrics['recall']:.4f}")
            print(f"  F1-Score: {metrics['f1-score']:.4f}")
            print()

    # Compute and print global metrics
    global_accuracy = accuracy_score(true_labels, predicted_labels)
    print(f"Global Metrics:")
    print(f"  Accuracy: {global_accuracy:.4f}")
    print("\n" + "=" * 40 + "\n")
