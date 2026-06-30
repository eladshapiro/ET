# send_to_eyestar.py (debug version)
import base64, json, threading
from typing import Any, Union
from datetime import datetime
import zmq

try:
    import numpy as _np
except Exception:
    _np = None

_SENTINEL = object()  # unique shutdown token


class TrackingData:
    def __init__(self, Label, BOX, Type, Cam, idx, pred, Thermal, time_stamp, image_shape, image, novelty_score=0.0, polygon='', explanation=''):
        self.Label = Label
        self.BOX = BOX
        self.Type = Type
        self.Cam = Cam
        self.idx = idx
        self.pred = pred
        self.Thermal = Thermal
        self.time_stamp = time_stamp
        self.image_shape = image_shape
        self.image = image
        self.novelty_score = novelty_score
        self.polygon = polygon
        self.explanation = explanation
        self.op_code = 'track'


class NoveltyData:
    def __init__(self, novelty_type, description, location, time_stamp, image_shape, image):
        self.novelty_type = novelty_type
        self.description = description
        self.location = location
        self.time_stamp = time_stamp
        self.image_shape = image_shape
        self.image = image
        self.op_code = 'novelty'


class DisplayMetaData:
    def __init__(self, display_meta_data, crop_text, is_enable_sensor_actions, time_stamp):
        self.display_meta_data = display_meta_data
        self.crop_text = crop_text
        self.time_stamp = time_stamp
        self.image = None
        self.op_code = 'keep_alive'
        self.is_enable_sensor_actions = is_enable_sensor_actions


def _to_jsonable(x):
    if x is None or isinstance(x, (bool, int, float, str)):
        return x
    if isinstance(x, (bytes, bytearray, memoryview)):
        try:
            return bytes(x).decode("utf-8", "replace")
        except Exception:
            return str(x)
    if isinstance(x, datetime):
        return x.isoformat()
    if _np is not None:
        if isinstance(x, _np.generic):
            return x.item()
        if isinstance(x, _np.ndarray):
            return x.tolist()
    if isinstance(x, dict):
        return {str(k): _to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set)):
        return [_to_jsonable(v) for v in x]
    if hasattr(x, "__dict__"):
        return _to_jsonable(vars(x))
    return str(x)


def _sanitize_payload(d: dict) -> dict:
    return {k: _to_jsonable(v) for k, v in d.items()}


def _publisher_loop(q: Any, url: str):
    try:
        # print(f"[eyestar] Publisher thread starting, binding PUB socket on {url}")
        ctx = zmq.Context()
        sock = ctx.socket(zmq.PUB)
        # Fast, clean shutdown behavior
        sock.setsockopt(zmq.LINGER, 0)
        sock.setsockopt(zmq.SNDHWM, 1000)

        try:
            sock.bind(url)
            # print("[eyestar] Publisher bound OK")
        except Exception as e:
            print(f"[eyestar] Publisher bind FAILED: {e!r}")
            try:
                sock.close(0)
            except Exception:
                pass
            try:
                ctx.term()
            except Exception:
                pass
            return

        while True:
            try:
                item = q.get()
            except Exception as e:
                # Queue was closed or broken during shutdown
                # print(f"[eyestar] queue get error: {e!r}")
                break

            # Clean shutdown signal
            if item is _SENTINEL or item is None:
                # print("[eyestar] Publisher thread: got sentinel, shutting down")
                break

            try:
                # Accept your three classes or a dict; ignore everything else silently
                if hasattr(item, "__dict__"):
                    send_dict = vars(item).copy()
                elif isinstance(item, dict):
                    send_dict = dict(item)
                else:
                    # Unexpected tail item (e.g., stray object()); skip without drama
                    # print(f"[eyestar] skip unsupported item type: {type(item).__name__}")
                    continue

                # Image handling exactly like original module
                img = send_dict.get("image")
                if img is not None:
                    send_dict["image_shape"] = getattr(img, "shape", None)
                    try:
                        send_dict["image"] = base64.b64encode(img.tobytes()).decode("utf-8")
                    except Exception:
                        send_dict["image"] = None  # drop invalid image but keep payload

                # Single-frame JSON string (compat with old receiver)
                message_json = json.dumps(send_dict, default=str)
                sock.send_string(message_json)

            except Exception as e:
                # Never let a bad item kill the thread
                print(f"[eyestar] publish error for item type {type(item).__name__}: {e!r}")
                continue

    except BaseException as e:
        # Catch any last-gasp errors so the interpreter doesn't emit a thread exception on exit
        print(f"[eyestar] publisher fatal (suppressed): {e!r}")
    finally:
        try:
            print("[eyestar] Publisher thread cleaning up sockets/context")
            try:
                sock.close(0)
            except Exception:
                pass
            try:
                ctx.term()
            except Exception:
                pass
        finally:
            print("[eyestar] Publisher thread exited")





def start_publisher_thread(url: str, eyestar_multiprocessing_queue: Any) -> threading.Thread:
    # print("[eyestar] Starting publisher thread…")
    t = threading.Thread(target=_publisher_loop, args=(eyestar_multiprocessing_queue, url))
    t.start()
    return t


def send_tracking_data(data_queue: Any,
                       data: Union[TrackingData, NoveltyData, DisplayMetaData]) -> None:
    # print(f"[eyestar] enqueue {type(data).__name__} (op_code={getattr(data, 'op_code', '?')})")
    data_queue.put(data)


def send_novelty_data(data_queue: Any, data: NoveltyData) -> None:
    print(f"[eyestar] enqueue NoveltyData (op_code={data.op_code})")
    data_queue.put(data)


def signal_publisher_thread_exit(data_queue: Any) -> None:
    print("[eyestar] enqueue shutdown sentinel")
    data_queue.put(_SENTINEL)


def join_publisher_thread(thread: threading.Thread) -> None:
    print("[eyestar] joining publisher thread…")
    thread.join(timeout=2.0)
    print("[eyestar] publisher thread joined")


def close_queue(data_queue: Any) -> None:
    print("[eyestar] closing queue…")
    try:
        data_queue.close()
        data_queue.join_thread()
    except Exception as e:
        print(f"[eyestar] queue close error: {e}")


def map_class_to_eyestar(input_class: str, confidence: float = 1.0):
    conf = round(confidence, 2)
    if input_class == 'Vehicle':
        return [0, conf, 0, 0, 0]
    elif input_class == 'Human':
        return [0, 0, conf, 0, 0]
    else:
        return [0, 0, 0, 0, 0]
