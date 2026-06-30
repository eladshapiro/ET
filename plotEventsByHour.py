import pandas as pd
import matplotlib.pyplot as plt
import os
import glob

with open('basePath.txt', 'r') as file:
    mainFolder = file.readline().strip()

folderName = 'realTime'
resultsDir = os.path.join(mainFolder, 'outResults', folderName)
dataFolder = os.path.join(resultsDir, 'Data')

anomalyFilesPath = glob.glob(os.path.join(dataFolder, 'classificationTrainEvents*.csv'))

# Initialize an empty DataFrame to store combined data
combined_df = pd.DataFrame()

# Load and combine data from all CSV files
for file_path in anomalyFilesPath:
    df = pd.read_csv(file_path)
    df['dateTime'] = pd.to_datetime(df['dateTime'])
    combined_df = pd.concat([combined_df, df])

# Group by date and hour, then count occurrences
date_hourly_counts = combined_df.groupby([combined_df['dateTime'].dt.date, combined_df['dateTime'].dt.hour]).size()

# Plotting
plt.figure(figsize=(12, 6))

# Plot each series with a different color
colors = plt.cm.tab20.colors[:len(anomalyFilesPath)]  # Using tab20 colormap directly
for i, (file_path, color) in enumerate(zip(anomalyFilesPath, colors)):
    df = pd.read_csv(file_path)
    df['dateTime'] = pd.to_datetime(df['dateTime'])
    hourly_counts = df.groupby([df['dateTime'].dt.date, df['dateTime'].dt.hour]).size()
    hourly_counts.plot(kind='bar', color=color, alpha=0.7, label=f'Data File {i+1}')

plt.xlabel('Date and Hour')
plt.ylabel('Number of Occurrences')
plt.title('Occurrences of DateTime by Date and Hour')
plt.xticks(rotation=45, ha='right')
plt.legend()
plt.grid(axis='y')
plt.tight_layout()
plt.show()
