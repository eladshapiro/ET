import json
import pickle
import sys
import threading

import tensorflow as tf
import os
import time
import cv2
import numpy as np


class TensorRTInference:
    def __init__(self, trt_model_path, skip_gpu_config):
        self.model, self.inference_function, self.input_tensor_name, \
            self.output_tensor_name, self.labels, self.image_resize = self.load_tensorrt_model(trt_model_path, skip_gpu_config)

        with open('num_CNN_features.json', 'r') as file:
            config = json.load(file)
            num_CNN_features = config["num_CNN_features"]

        counter = 0
        while True:

            counter += 1

            output_dict = self.inference_function.structured_outputs

            if len(output_dict) == 2:
                break  # Exit the loop

            time.sleep(0.1)

            if counter == 20:
                print('Need to train model again, since it\'s probably was trained without the features output layer')
                sys.exit()

        if output_dict['dense'].shape[1] != num_CNN_features:
            print('Error - Model last dense layer was trained with different size then trying to inference')
            sys.exit()

        features_shape = (None, num_CNN_features)
        self.features_layer_name = [key for key, value in output_dict.items() if value.shape == features_shape][0]
        self.predictions_layer_name = [key for key in output_dict if key != self.features_layer_name][0]

        with open(os.path.join(trt_model_path, 'classes.json'), 'r') as file:
            self.color_data = json.load(file)

        self.dummy_frame = np.random.randint(0, 255, size=(self.image_resize[1], self.image_resize[0], 3),
                                             dtype=np.uint8)

        self.input_frame = None
        self.input_frame_lock = threading.Lock()

        self.stopInferThread = False

        self.waitForInfer_event = threading.Event()

        self.predicted_class_label = None
        self.predicted_probability = None
        self.inference_time = None
        self.predictions_probabilities = None

        self.features = None

        self.doInfer(self.dummy_frame)

        # Start a separate thread for continuous inference
        self.inference_thread = threading.Thread(target=self.continuous_inference)
        self.inference_thread.daemon = True  # Daemonize the thread (exit when the main program exits)
        self.inference_thread.start()

    def label_to_color(self, label):
        if label in self.color_data:
            color = tuple(self.color_data[label]["color"])
            return color
        else:
            # Default color if label not found
            return 0, 0, 0  # Default to black or any other default color

    @staticmethod
    def load_tensorrt_model(model_path, skip_gpu_config):
        if not skip_gpu_config:
            # Limiting GPU memory growth
            # By default, TensorFlow maps nearly all of the GPU memory of all GPUs (subject to CUDA_VISIBLE_DEVICES)
            # visible to the process. This is done to more efficiently use the relatively precious GPU memory resources
            # on the devices by reducing memory fragmentation. To limit TensorFlow to a specific set of GPUs,
            # use the tf.config.set_visible_devices method.
            # https://www.tensorflow.org/guide/gpu#limiting_gpu_memory_growth
            gpus = tf.config.list_physical_devices('GPU')
            tf.config.experimental.set_memory_growth(gpus[0], True)

        trt_saved_model = tf.saved_model.load(model_path)
        inference_function = trt_saved_model.signatures["serving_default"]
        input_tensor_name = list(inference_function.structured_input_signature[1].keys())[0]
        output_tensor_name = list(inference_function.structured_outputs.keys())[0]

        labelsPath = os.path.join(model_path, 'cnn_labels.json')
        with open(labelsPath, 'r') as json_file:
            labels = {int(key): value for key, value in json.load(json_file).items()}

        image_resize_path = os.path.join(model_path, 'image_resize.pkl')
        with open(image_resize_path, 'rb') as file:
            loaded_image_resize = pickle.load(file)

        return trt_saved_model, inference_function, input_tensor_name, output_tensor_name, labels, loaded_image_resize

    @staticmethod
    def preprocess_images_batch(imgs):
        imgs_array = np.array(imgs)
        imgs_gray = np.array([cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) for img in imgs_array])
        imgs_expanded = np.expand_dims(imgs_gray, axis=-1)
        imgs_expanded = np.expand_dims(imgs_expanded, axis=0)  # Assuming batch dimension is added at axis=0
        imgs_normalized = imgs_expanded / 255.0  # Normalize pixel values to [0, 1]
        return imgs_normalized

    def preprocess_image(self, img):
        # img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # The image pre-process should be the same as done in the training phase
        # we work on BW images, because we don't have enough samples we can use color.
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        # img = cv2.resize(img, self.image_resize, interpolation=cv2.INTER_NEAREST)
        img = np.expand_dims(img, axis=0)
        img = np.expand_dims(img, axis=-1)
        img = img / 255.0  # Normalize pixel values to [0, 1]
        return img

    # The continuous_inference mechanism effectively maintains the readiness of the inference engine. In sporadic
    # inference calls, the response time is a few milliseconds. However, with consecutive calls, the initial ones
    # take only a few milliseconds, and the subsequent ones become even faster. This approach ensures that the
    # inference engine remains active consistently. Consequently, when sporadic inference requests occur,
    # the response time is notably quicker. The utilization of a queue guarantees that we patiently await the
    # accurate response from the inference process.
    def infer(self, image):
        with self.input_frame_lock:
            self.input_frame = image

        self.waitForInfer_event.set()

        while self.waitForInfer_event.is_set():
            time.sleep(1 / 10 ** 6)

        return self.predicted_class_label, self.predicted_probability, self.inference_time, \
            self.predictions_probabilities[0], self.features.reshape(-1)

    def continuous_inference(self):
        while not self.stopInferThread:
            if self.waitForInfer_event.is_set():
                with self.input_frame_lock:
                    self.predicted_class_label, self.predicted_probability, self.inference_time, \
                        self.predictions_probabilities, self.features = self.doInfer(self.input_frame)
                    self.input_frame = None
                    self.waitForInfer_event.clear()
            else:
                time.sleep(1 / 10 ** 6)
                # after in centroid tracker infer a list of images (and not 1 by 1). This approcach is faster

                # start = time.time()
                # self.doInfer(self.dummy_frame)
                # print(round((time.time()- start)*1000, 1))

    def doInfer(self, image):
        input_image = self.preprocess_image(image)

        start_time = time.time()

        outputs = self.inference_function(**{self.input_tensor_name: tf.constant(input_image, dtype=tf.float32)})
        predictions = outputs[self.predictions_layer_name].numpy()
        features = outputs[self.features_layer_name].numpy()

        inference_time = round((time.time() - start_time) * 1000, 1)

        predicted_class_index = np.argmax(predictions)

        predicted_class_label = self.labels.get(predicted_class_index, "Unknown")

        predicted_probability = predictions[0][predicted_class_index]

        return predicted_class_label, predicted_probability, inference_time, predictions, features

    def stop_inference_thread(self):
        self.stopInferThread = True
        self.inference_thread.join()
