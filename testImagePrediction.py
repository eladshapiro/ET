import glob
import os
import random
import time

import cv2

from tensorRT_utils import TensorRTInference

# Example usage
mainFolder = '/home/eliran/Desktop/anomalyResults'
folderName = 'realTime'
resultsDir = os.path.join(mainFolder, 'outResults', folderName)
modelsFolder = os.path.join(mainFolder, 'outResults', 'Models')

tensorrt_model_path = os.path.join(modelsFolder, 'model_Ch_12_trt')

folder_path = '/home/eliran/Desktop/anomalyResults/outResults/realTime/Dataset/Ch_12/test/Vehicle/'

image_files = [file for file in glob.glob(os.path.join(folder_path, '*.png'))]

counter = 0

image_id_counter = 0

# Simulate multi channel inferring
numOf_trt = 1

trt = {}
for i in range(numOf_trt):
    trt[i] = TensorRTInference(tensorrt_model_path)

numOfBBInFrame = 10

# Iterate over the image files
start = time.time()
for image_path in image_files:

    counter += 1

    image = cv2.imread(image_path)

    for i in range(numOf_trt):
        start = time.time()
        predicted_class_label, predicted_probability, inference_time = trt[i].infer(image)
        end = time.time()

        # print(f'(TRT {i} - {counter}) {inference_time}msec {predicted_class_label} ({round((end - start) * 1000, 1)})')
        print(f'(TRT {i} - {counter}) {inference_time}msec {predicted_class_label} ({predicted_probability:.2f} probability) ({round((end - start) * 1000, 1)}ms)')

    # The following two time delays are implemented to ensure that the TensorRT engine remains active and doesn't
    # experience a cooldown period. It has been noted that sporadic inference can lead to increased inference times.
    # The TensorRTInference class continually performs inference on dummy images to maintain engine readiness and
    # prevent cooling down.

    # Simulate inference performance of multiple BB within the same frame (1-30msec)
    time.sleep(random.randint(1, 30) / 1000)

    if counter % numOfBBInFrame == 0:
        print('sleep')
        # Simulate not inferring anything between 1-2sec
        time.sleep(random.randint(1, 2000) / 1000)

end = time.time()

print(f'Total prediction {counter} in {round((end - start) * 1000, 1)}msec')

for i in range(numOf_trt):
    trt[i].stop_inference_thread()
