import cv2
import numpy as np
import os
import pandas as pd
from matplotlib import cm
import glob
import matplotlib.pyplot as plt

colNames = ['Object ID', 'Sensor ID', 'Start Frame', 'End Frame', 'cX', 'cY', 'vX', 'vY', 'area', 'aspectRatio',
            'lifeCount',
            'visibleCount',
            'startLocationX', 'endLocationX', 'startLocationY', 'endLocationY', 'pathLength', 'stdX', 'stdY', 'maxVelocity',
            'hour', 'weekDay', 'dateTime', 'Score', 'Tag', 'False Alarm Probability', 'Is Novelty (ended)']

# trainTestFeaturesLables = ['cX', 'cY', 'lifeCount', 'area', 'startLocationX', 'endLocationX', 'startLocationY',
#                            'endLocationY', 'stdX', 'stdY', 'aspectRatio']

trainTestFeaturesLables = ['cX', 'cY', 'stdX', 'stdY']

features = [colNames.index(x) for x in trainTestFeaturesLables]

df = pd.read_csv('C:\\Users\\USER\\Desktop\\outResults\\realTime_1\\realTimeScoring.csv')
# df = df.sort_values(by=['dateTime']).reset_index(drop=True)
# ax = df['Score'].plot()
# plt.show()

df = df.loc[df['Score'] > 0.5]
df_train = df[df['Tag'] != 1].copy()

df_train = pd.concat([df_train], ignore_index=True)
trainData = df_train[trainTestFeaturesLables]
model = iso.iForest(ntrees=100, sample=256, exlevel=(len(trainTestFeaturesLables)-1)).fit(trainData.to_numpy())

eventScore, treesScore = model.compute_paths(df[trainTestFeaturesLables].to_numpy())
df['New Score'] = eventScore

TP = len(df.loc[(df['Tag'] == 1) & (df['New Score'] > 0.5)])
FP = len(df.loc[(df['Tag'] == 0) & (df['New Score'] > 0.5)])
recall = TP / len(df.loc[(df['Tag'] == 1)])
FAR = FP / len((df['New Score'] > 0.5))

print(FAR)
print(recall)

# print(df[df['Tag'] == 1].mean())

df.to_csv('C:\\Users\\USER\\Desktop\\outResults\\realTime_1\\newScores.csv', index=False)

videosFileName = glob.glob('C:\\Users\\USER\\Desktop\\outResults\\realTime_1\\*_*_*.mp4')

cap = cv2.VideoCapture(videosFileName[0])

ret, img_raw = cap.read()

cap.release()

# df = df[~df['Score'].isnull()].reset_index()

# amp = df['Score'].max() - df['Score'].min()
amp = 0.5

for idx in df.index:
    x, y = df.loc[idx, ['cX', 'cY']]
    event = df.iloc[[idx]]
    # normScore = (event['Score'].to_numpy()[0] - df['Score'].min()) / amp
    normScore = event['New Score'].to_numpy()[0]
    color = cm.jet(normScore)[0:3]
    color = tuple([round(x * 255) for x in color])
    color = (color[2], color[1], color[0])
    if event['Tag'].values == 1:
        cv2.circle(img_raw, (int(x), int(y)), 4, color, -1)
    else:
        cv2.circle(img_raw, (int(x), int(y)), 2, color, -1)

cv2.imshow('Scene', img_raw)

cv2.waitKey(0)

# roi = cv2.selectROI('Predicted Events', img_raw)
#
# print(roi)
#
# ROIdf = df.loc[(df['cX'] > roi[0]) & (df['cX'] < roi[0] + roi[2]) &
#                (df['cY'] > roi[1]) & (df['cY'] < roi[1] + roi[3])]
#
# pd.set_option('display.max_columns', None)
# pd.set_option('display.width', 1000)
# print(ROIdf.head(20))
#
# cv2.waitKey(0)
