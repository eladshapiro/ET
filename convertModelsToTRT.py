import shutil
from tensorflow.python.compiler.tensorrt import trt_convert as trt
import re
import os

mainFolder = '/home/eliran/Desktop/anomalyResults'
folderName = 'realTime'
resultsDir = os.path.join(mainFolder, 'outResults', folderName)
modelsFolder = os.path.join(resultsDir, 'Models')

for ch in os.listdir(modelsFolder):

    if not re.match(r'model_Ch_\d+$', ch):
        continue

    modelPath = os.path.join(modelsFolder, ch)

    trtPath = modelPath + '_trt'

    # Remove the entire directory and its contents if it exists
    if os.path.exists(trtPath):
        shutil.rmtree(trtPath)

    # Create the directory
    os.makedirs(trtPath)

    # Convert the TensorFlow model to TensorRT format
    converter = trt.TrtGraphConverterV2(input_saved_model_dir=modelPath)

    trt_func = converter.convert()

    # Save the converted TensorRT model to the specified directory
    converter.save(trtPath)
    converter.summary()

    shutil.copy(os.path.join(modelPath, 'labels.json'), trtPath)
    shutil.copy(os.path.join(modelPath, 'image_resize.pkl'), trtPath)

    # The converted TensorRT model is saved in the specified directory
    print(f'TensorRT model saved to: {trtPath}')
