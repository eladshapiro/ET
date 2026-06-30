import threading
import time
import numpy as np


class XgboostInference:
    """
    Low-jitter single-flight XGBoost inference worker.

    Key fixes vs original:
      1) No busy-wait in infer(): uses a done Event to block efficiently.
      2) No continuous idle inplace_predict() loop: optional one-time warmup only.
      3) Fewer surprise copies: normalize input to contiguous float32.
      4) Uses perf_counter for timing (better resolution/monotonic).
    """

    def __init__(self, model, xgboost_type=None, labels=None, threshold=None, warmup=True):
        self.predicted_class_probability = None
        self.labels = labels or {}
        self.xgboost_type = xgboost_type
        self.threshold = threshold

        self.xgb_model = model
        self.booster = model.get_booster()
        self.booster.set_param({"nthread": 1})

        # Expect 9 features in your current code; keep warmup row consistent
        self._dummy_row = np.random.rand(1, 9).astype(np.float32, order="C")

        self.input_row = None
        self.input_row_lock = threading.Lock()

        self.stopInferThread = False

        # Request + done events (replaces busy-wait)
        self.waitForInfer_event = threading.Event()   # "request is ready"
        self.inferDone_event = threading.Event()      # "result is ready"

        self.predicted_class_label = None
        self.inference_time = None
        self.predictions_probabilities = None

        # Optional one-time warmup (avoids perpetual CPU burn)
        if warmup:
            _ = self.booster.inplace_predict(self._dummy_row)

        # Start a separate thread for continuous inference
        self.inference_thread = threading.Thread(target=self.continuous_inference, name="xgb_infer_worker")
        self.inference_thread.daemon = True
        self.inference_thread.start()

    def infer(self, row_data):
        """
        Submit a request and block until the worker finishes.
        """
        # Normalize input here to reduce variance and avoid worker-side copies if you prefer.
        data = np.asarray(row_data, dtype=np.float32, order="C")
        if data.ndim == 1:
            data = data[None, :]  # shape (1, n_features)

        with self.input_row_lock:
            self.input_row = data
            self.inferDone_event.clear()  # must clear before triggering
            self.waitForInfer_event.set()

        # Efficient wait (no busy loop)
        self.inferDone_event.wait()

        return self.predicted_class_label, self.predicted_class_probability, self.inference_time

    def continuous_inference(self):
        while not self.stopInferThread:
            # Block until a request arrives (prevents CPU spin)
            self.waitForInfer_event.wait(timeout=0.1)
            if self.stopInferThread:
                break
            if not self.waitForInfer_event.is_set():
                continue

            # Pull request
            with self.input_row_lock:
                data = self.input_row
                self.input_row = None
                self.waitForInfer_event.clear()

            # Time only the model + postproc here (or move start earlier if you want end-to-end)
            start_time = time.perf_counter()

            probabilities = self.booster.inplace_predict(data)

            if self.xgboost_type == 1:
                # Binary threshold-based prediction
                pred = (probabilities > self.threshold).astype(int)
                self.predicted_class_label = pred
                self.predicted_class_probability = np.where(pred == 0, 1 - probabilities, probabilities)

            elif self.xgboost_type == 2:
                if probabilities.ndim == 1:
                    # Binary classification: probs are for positive class
                    predicted_class_ind = (probabilities > 0.5).astype(int)
                    self.predicted_class_probability = probabilities
                else:
                    # Multi-class: pick argmax
                    predicted_class_ind = probabilities.argmax(axis=1)
                    self.predicted_class_probability = probabilities[np.arange(len(probabilities)), predicted_class_ind]

                # Map indices -> labels (keeps your behavior)
                self.predicted_class_label = [self.labels.get(int(i)) for i in predicted_class_ind]

            else:
                # Fallback: return raw probabilities if type not provided
                self.predicted_class_label = None
                self.predicted_class_probability = probabilities

            self.inference_time = round((time.perf_counter() - start_time) * 1000, 1)

            # Signal completion
            self.inferDone_event.set()

    def stop_inference_thread(self):
        self.stopInferThread = True
        # Wake the worker if it's waiting
        self.waitForInfer_event.set()
        self.inference_thread.join()
