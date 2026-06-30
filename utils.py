import os
import pickle
import time

import numpy as np
import cv2

from collections import deque

import socket, json


def batch_org_to_disp(display_width, display_height, active_crop, rois):
    """
    Map a list of ROIs from original-frame coords → display-frame coords.

    :param display_width:  width of the display area
    :param display_height: height of the display area
    :param active_crop:    (px, py, cw, ch) — origin & size of the crop in original-frame coords
    :param rois:           list of (x1, y1, x2, y2) in original-frame coords
    :return:               list of (dx1, dy1, dx2, dy2) in display-frame coords
    """
    px, py, cw, ch = active_crop
    sx = display_width / cw
    sy = display_height / ch

    transformed = []
    for x1, y1, x2, y2 in rois:
        dx1 = int((x1 - px) * sx)
        dy1 = int((y1 - py) * sy)
        dx2 = int((x2 - px) * sx)
        dy2 = int((y2 - py) * sy)
        transformed.append((dx1, dy1, dx2, dy2))

    return transformed


def calc_vmd_score(foreground_difference, startX, startY, endX, endY):
    roi = foreground_difference[startY:endY, startX:endX]

    sum_detected = np.sum(roi)

    # Apply sigmoid function to scale the sum
    k = 0.0005  # Steepness of the sigmoid (adjust as needed)
    x0 = 5000  # Midpoint of the sigmoid (adjust based on expected ranges)
    vmd_score = 1 / (1 + np.exp(-k * (sum_detected - x0)))

    return vmd_score


def calc_isolated_pixels(fg_mask, fg_mask_morph):
    diff_mask = cv2.subtract(fg_mask, fg_mask_morph)

    # Threshold the result to ensure it's binary
    _, diff_mask = cv2.threshold(diff_mask, 127, 255, cv2.THRESH_BINARY)

    # Define a kernel to count neighbors (3x3)
    kernel = np.ones((3, 3), dtype=np.uint8)
    kernel[1, 1] = 0  # Exclude the central pixel

    # Convolve to count pixel and neighbor values
    neighbor_count = cv2.filter2D(diff_mask, -1, kernel)

    # Isolated pixels are those with a value of 255 and no neighbors
    isolated_pixels = (diff_mask == 255) & (neighbor_count == 0)

    # Count isolated pixels
    num_isolated_pixels = np.sum(isolated_pixels)

    return num_isolated_pixels


def update_mog2_calibration(tracker_window_name, frame_number, num_isolated_pixels,
                            response_time_frames,
                            history, calibrate_mog2_thresholds,
                            initial_min_pixel_std):
    improvement_threshold = 1
    std_threshold = 5
    history_length = 5
    stable_mog_2_thresholds = False

    # # Keep the buffer size fixed by popping from the front
    # while len(num_isolated_pixels) > response_time_frames:
    #     num_isolated_pixels.pop(0)

    # Update the moving average of isolated pixels
    # stat_num_isolated_pixels = np.median(num_isolated_pixels[-response_time_frames:])
    stat_num_isolated_pixels = np.median(num_isolated_pixels)
    current_min_pixel_std = cv2.getTrackbarPos('MOG2 min gaussian width', tracker_window_name)

    # Append the current stat to history
    history.append(stat_num_isolated_pixels)
    if len(history) > history_length:
        history.pop(0)

    # Check for trends
    if len(history) == history_length:
        # Calculate differences between consecutive values
        differences = [history[i + 1] - history[i] for i in range(len(history) - 1)]

        # Check for a trend
        average_change = abs(sum(differences) / len(differences))
        std = np.std(history)

        if average_change <= improvement_threshold and std <= std_threshold:
            is_trend_improving = False
        else:
            is_trend_improving = True

        if not is_trend_improving:
            set_min_pixels_std = initial_min_pixel_std - history_length
            print(f"Frame num: {frame_number}, Trend has decayed. Set min std to: {set_min_pixels_std}.")
            # print(f'Isolated pixels history: {history}')
            # print(f'Isolated pixels history differences: {differences}')
            # print(f'Average change in differences: {average_change}')
            # print(f'History std: {std:.1f}')
            cv2.setTrackbarPos('MOG2 min gaussian width', tracker_window_name, set_min_pixels_std)
            calibrate_mog2_thresholds = False
            stable_mog_2_thresholds = True
        else:
            print(
                f"Frame num: {frame_number}, trend is improving with min std = {current_min_pixel_std}. Incrementing value ({stat_num_isolated_pixels:.0f} isolated pixels).")
            initial_min_pixel_std = current_min_pixel_std
            current_min_pixel_std += 1
            cv2.setTrackbarPos('MOG2 min gaussian width', tracker_window_name, current_min_pixel_std)
    else:
        print(
            f"Frame num: {frame_number}, trend is improving with min std = {current_min_pixel_std}. Incrementing value ({stat_num_isolated_pixels:.0f} isolated pixels).")
        current_min_pixel_std += 1
        cv2.setTrackbarPos('MOG2 min gaussian width', tracker_window_name, current_min_pixel_std)

    return calibrate_mog2_thresholds, stable_mog_2_thresholds, initial_min_pixel_std


def save_compressed_state_vectors(compressed_state_vectors, shape, file_name):
    """
    Save compressed state vectors and their original shape to a file using pickle.
    """
    start_time = time.perf_counter()
    try:
        data_to_save = {
            "compressed_vectors": compressed_state_vectors,
            "shape": shape
        }
        with open(file_name, "wb") as file:
            pickle.dump(data_to_save, file)
    except Exception as e:
        print(f"Failed to save compressed state vectors to {file_name}: {e}")
    # print(f'save time: {(time.perf_counter() - start_time) * 1000:.1f} msec')


def load_compressed_state_vectors_and_save_as_csv(pickle_file_name, csv_file_name):
    """
    Load compressed state vectors and their original shape from a pickle file,
    decompress them, and save the uncompressed data to a CSV file.
    """
    try:
        # Load compressed data and shape from pickle file
        with open(pickle_file_name, "rb") as file:
            data = pickle.load(file)

        compressed_state_vectors = data["compressed_vectors"]
        shape = data["shape"]

        # Decompress into full matrix
        uncompressed_data = []
        for indices, values in compressed_state_vectors:
            decompressed_vector = np.zeros(shape[1], dtype=values.dtype)
            decompressed_vector[indices] = values
            uncompressed_data.append(decompressed_vector)

        uncompressed_data = np.array(uncompressed_data)

        # Save uncompressed data to CSV
        # np.savetxt(csv_file_name, uncompressed_data, delimiter=",", fmt="%.2f")
        # print(f"Uncompressed state vectors saved to {csv_file_name}")

    except Exception as e:
        print(f"Failed to load and save state vectors: {e}")
        return None  # Return None explicitly if an exception occurs

    return uncompressed_data  # Ensure data is returned if no exceptions occur



def read_config(file_path):
    config = {}
    with open(file_path, 'r') as file:
        for line in file:
            # Remove leading/trailing whitespace
            line = line.strip()
            # Skip empty lines and comments
            if not line or line.startswith('#'):
                continue
            # Ensure the line has a key-value pair
            if '=' in line:
                key, value = line.split('=', 1)  # Split into exactly two parts
                config[key.strip()] = value.strip()  # Add to dictionary
    return config


def resize_image(image, target_width, target_height):
    if target_width is None:
        return image
    return cv2.resize(image, (target_width, target_height), interpolation=cv2.INTER_AREA)


def pan_zoom_remote_listener(processor, stop_event,
                             host='0.0.0.0', port=9999,
                             backlog=1, timeout=1.0):
    """
    Listens for pan/zoom commands over TCP.
    Exits cleanly when stop_event.is_set() is True.

    Sample TCP command usage from Windows CMD (using ncat):
    (Install Nmap or ncat to get `ncat.exe`)

    :: 1) Zoom in at center (flags = -1)
    echo {"action":"zoom","x":0.5,"y":0.5,"flags":-1} | ncat 10.199.240.125 9999

    :: 2) Start pan at center
    echo {"action":"pan_start","x":0.5,"y":0.5} | ncat 10.199.240.125 9999

    :: 3) Move pan to the right (x goes from 0.5→0.6)
    echo {"action":"pan_move","x":0.6,"y":0.5} | ncat 10.199.240.125 9999

    :: 4) End pan
    echo {"action":"pan_end"} | ncat 10.199.240.125 9999

    :: 5) Zoom out at center (flags = +1)
    echo {"action":"zoom","x":0.5,"y":0.5,"flags":1} | ncat 10.199.240.125 9999

    :: 6) Turn on metadata display
    echo {"action":"display_meta","value":true} | ncat 10.199.240.125 9999

    :: 7) Turn off metadata display
    echo {"action":"display_meta","value":false} | ncat 10.199.240.125 9999

    :: 8) Enable sensor actions
    echo {"action":"is_enable_sensor_actions","value":true} | ncat 10.199.240.125 9999

    :: 9) Disable sensor actions
    echo {"action":"is_enable_sensor_actions","value":false} | ncat 10.199.240.125 9999

    :: 10) Reset the view
    echo {"action":"reset"} | ncat 10.199.240.125 9999
    """

    server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server_sock.bind((host, port))
    server_sock.listen(backlog)
    server_sock.settimeout(timeout)
    print(f"[remote] Pan/Zoom TCP listening on {host}:{port}")

    try:
        while not stop_event.is_set():
            try:
                client_sock, addr = server_sock.accept()
                with client_sock:
                    try:
                        data = client_sock.recv(1024)
                        if not data:
                            continue

                        try:
                            cmd = json.loads(data.decode())
                        except json.JSONDecodeError:
                            continue

                        print(cmd)

                        action = cmd.get('action')
                        x, y = cmd.get('x', 0), cmd.get('y', 0)
                        flags = cmd.get('flags', 0)

                        disp_h, disp_w = processor.current_frame_display.shape[:2]
                        x = int(x * disp_w)
                        y = int(y * disp_h)

                        if action == 'pan_start':
                            processor.pan_start_pt(x, y)
                        elif action == 'pan_move':
                            processor.pan_move(x, y)
                        elif action == 'pan_end':
                            processor.pan_end()
                        elif action == 'zoom':
                            processor.zoom_at(x, y, flags)
                        elif action == 'display_meta':
                            processor.display_meta_data = bool(cmd.get('value', False))
                        elif action == 'is_enable_sensor_actions':
                            processor.is_enable_sensor_actions = bool(cmd.get('value', False))
                        elif action == 'reset':
                            processor.reset_view()

                        # Acknowledge command receipt
                        client_sock.sendall(b'ACK')

                    except ConnectionResetError:
                        print("[remote] Client disconnected abruptly (connection reset)")
                    except Exception as e:
                        print(f"[remote] Unexpected client handler error: {e}")

            except socket.timeout:
                continue

    finally:
        server_sock.close()


class PanZoomProcessor:
    def __init__(self, full_w, full_h, ignores_areas_file_path, display_for_user):

        self.display_meta_data = True
        self.is_enable_sensor_actions = False

        # full image dimensions
        self.full_w = full_w
        self.full_h = full_h

        # current crop in full-res coords: (px, py, cw, ch)
        self.current_crop = (0, 0, full_w, full_h)

        # display frame (numpy array) that you're showing via cv2.imshow
        self.current_frame_display = None

        # panning state
        self.panning = False
        self.pan_start = None
        self.pan_origin = None

        # — ignore-area support —
        try:
            with open(ignores_areas_file_path, 'rb') as f:
                self.ignore_rectangles = pickle.load(f)
        except FileNotFoundError:
            self.ignore_rectangles = []  # List to store rectangles as (x1, y1, x2, y2)

        self.pending_ignore_rect = None  # preview until “i” pressed
        self.selected_ignore_idx = -1  # index of chosen rect
        self.is_drawing_ignore = False
        self.ignore_start_pt = None

    def reset_view(self):
        self.current_crop = (0, 0, self.full_w, self.full_h)
        self.panning = False
        self.pan_start = None
        self.pan_origin = None
        self.is_enable_sensor_actions = False

    def pan_start_pt(self, x, y):
        self.panning = True
        self.pan_start = (x, y)
        self.pan_origin = self.current_crop

    def pan_move(self, x, y):
        if not self.panning or self.current_frame_display is None:
            return
        px, py, cw, ch = self.pan_origin
        disp_h, disp_w = self.current_frame_display.shape[:2]
        fx, fy = cw / disp_w, ch / disp_h
        dx, dy = x - self.pan_start[0], y - self.pan_start[1]
        nx = px - int(dx * fx)
        ny = py - int(dy * fy)
        # clamp
        nx = max(0, min(self.full_w - cw, nx))
        ny = max(0, min(self.full_h - ch, ny))
        self.current_crop = (nx, ny, cw, ch)

    def pan_end(self):
        self.panning = False
        self.pan_start = None
        self.pan_origin = None

    def zoom_at(self, x, y, flags):
        if self.panning or self.current_frame_display is None:
            return
        px, py, cw, ch = self.current_crop
        disp_h, disp_w = self.current_frame_display.shape[:2]
        fx, fy = cw / disp_w, ch / disp_h
        mx = px + int(x * fx)
        my = py + int(y * fy)

        # wheel: flags>0 → zoom out, flags<0 → zoom in
        scale = (1 / 0.9) if flags > 0 else 0.9
        new_cw = int(round(cw * scale))
        aspect = ch / float(cw)
        new_ch = int(round(new_cw * aspect))

        new_px = int(round(mx - (new_cw * (mx - px) / cw)))
        new_py = int(round(my - (new_ch * (my - py) / ch)))

        # minimum crop size
        MIN_CROP = 50
        if new_cw < MIN_CROP:
            scale_min = MIN_CROP / float(cw)
            new_cw = MIN_CROP
            new_ch = int(round(ch * scale_min))
            new_px = int(round(mx - (mx - px) * scale_min))
            new_py = int(round(my - (my - py) * scale_min))

        # clamp to image
        if new_px < 0:                 new_px = 0
        if new_py < 0:                 new_py = 0
        if new_px + new_cw > self.full_w:
            new_px = self.full_w - new_cw
        if new_py + new_ch > self.full_h:
            new_py = self.full_h - new_ch

        # if zoomed all the way out, show full image
        if new_cw >= self.full_w or new_ch >= self.full_h:
            self.current_crop = (0, 0, self.full_w, self.full_h)
            self.is_enable_sensor_actions = False
        else:
            self.current_crop = (new_px, new_py, new_cw, new_ch)
            self.is_enable_sensor_actions = True

    def _disp_to_original(self, x_disp, y_disp):
        """Display coords → full-res coords via current_crop."""
        px, py, cw, ch = self.current_crop
        dh, dw = self.current_frame_display.shape[:2]
        return (
            px + x_disp * cw / dw,
            py + y_disp * ch / dh
        )

    def _original_to_disp(self, x_org, y_org):
        """Full-res coords → display coords."""
        px, py, cw, ch = self.current_crop
        dh, dw = self.current_frame_display.shape[:2]
        return (
            int((x_org - px) * dw / cw),
            int((y_org - py) * dh / ch)
        )

    @staticmethod
    def on_mouse(event, x, y, flags, param):
        p = param

        # right button pan (unchanged)
        if event == cv2.EVENT_RBUTTONDOWN:
            p.pan_start_pt(x, y)
        elif event == cv2.EVENT_MOUSEMOVE:
            p.pan_move(x, y)
        elif event == cv2.EVENT_RBUTTONUP:
            p.pan_end()

        # mouse wheel zoom DISABLED — collided with the program's own wheel zoom.
        # Ignore wheel events here so they fall through to the in-program handler.
        if event == cv2.EVENT_MOUSEWHEEL:
            return

        ctrl_down = bool(flags & cv2.EVENT_FLAG_CTRLKEY)
        shift_down = bool(flags & cv2.EVENT_FLAG_SHIFTKEY)

        # ---- POLYGON: CTRL + left click ----
        if ctrl_down and event == cv2.EVENT_LBUTTONUP:
            if hasattr(p, "on_left_click") and callable(getattr(p, "on_left_click")):
                ox, oy = p._disp_to_original(x, y)
                p.on_left_click(float(ox), float(oy), x, y, flags)
            return

        # ---- IGNORE-AREAS: SHIFT only ----
        ignore_mode = shift_down
        if not ignore_mode:
            return

        if event == cv2.EVENT_LBUTTONDOWN:
            p.is_drawing_ignore = True
            p.ignore_start_pt = (x, y)
            p.pending_ignore_rect = None

        elif event == cv2.EVENT_MOUSEMOVE and p.is_drawing_ignore:
            sx, sy = p.ignore_start_pt
            o1 = p._disp_to_original(sx, sy)
            o2 = p._disp_to_original(x, y)
            x1o, x2o = sorted((o1[0], o2[0]))
            y1o, y2o = sorted((o1[1], o2[1]))
            p.pending_ignore_rect = [x1o, y1o, x2o, y2o]

        elif event == cv2.EVENT_LBUTTONUP and p.is_drawing_ignore:
            p.is_drawing_ignore = False
            sx, sy = p.ignore_start_pt
            dx, dy = x - sx, y - sy

            if abs(dx) < 5 and abs(dy) < 5:
                ox, oy = p._disp_to_original(x, y)
                p.selected_ignore_idx = -1
                for i, (x1, y1, x2, y2) in enumerate(p.ignore_rectangles):
                    if x1 <= ox <= x2 and y1 <= oy <= y2:
                        p.selected_ignore_idx = i
                        break
            else:
                o1 = p._disp_to_original(sx, sy)
                o2 = p._disp_to_original(x, y)
                x1o, x2o = sorted((o1[0], o2[0]))
                y1o, y2o = sorted((o1[1], o2[1]))
                p.pending_ignore_rect = [x1o, y1o, x2o, y2o]

def process_frame(frame, active_crop, display_width, display_height, full_dims,
                  interpolation=cv2.INTER_NEAREST):
    """
    active_crop is in the coordinate system of `full_dims` (full_w, full_h).
    Map it to the actual `frame` size, then crop and resize.

    `interpolation` defaults to INTER_NEAREST (fastest — used by the live
    pipeline). Pass INTER_AREA when the source is high-resolution and the
    target may be smaller, e.g. for the synopsis viewer where the rendered
    composite is at bg's native res and gets downsampled to display size.
    """
    H, W = frame.shape[:2]
    full_w, full_h = full_dims

    # map crop from full_dims -> frame coords
    sx = W / float(full_w)
    sy = H / float(full_h)

    px, py, cw, ch = active_crop
    px = int(round(px * sx))
    py = int(round(py * sy))
    cw = int(round(cw * sx))
    ch = int(round(ch * sy))

    # clamp to frame
    px = max(0, min(px, W - 1))
    py = max(0, min(py, H - 1))
    cw = max(1, min(cw, W - px))
    ch = max(1, min(ch, H - py))

    cropped_frame = frame[py:py + ch, px:px + cw]
    current_frame_display = cv2.resize(
        cropped_frame, (display_width, display_height), interpolation=interpolation
    )

    crop_text = None
    # compare against full_dims (not frame shape) because that's the crop’s source space
    if not (px == 0 and py == 0 and cw == int(round(full_w * sx)) and ch == int(round(full_h * sy))):
        crop_text = f"Crop Size: {cw}x{ch}"

    return current_frame_display, crop_text


def get_polygon_label_name_at(x, y, mask, label_registry, use_polygons):
    """
    Returns the label name at the given (x, y) coordinate using the mask and label registry.
    Returns None if the coordinate is out of bounds or background.
    """

    DUMMY_POLY_LABEL = "All"

    # Polygons disabled → return dummy polygon
    if not use_polygons:
        return DUMMY_POLY_LABEL

    if y < 0 or y >= mask.shape[0] or x < 0 or x >= mask.shape[1]:
        return None  # Out of bounds

    label_id = mask[y, x]
    if label_id == 0:
        return DUMMY_POLY_LABEL  # Outside all defined zones → default "All"

    # Reverse lookup: find label name by ID
    for name, info in label_registry.items():
        if info["id"] == label_id:
            return name

    return None  # ID not found in registry
