import time
import numpy as np
from ocsort import OCSort
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

# Simulation parameters
num_objects = 15
num_frames = 100
frame_w, frame_h = 1280, 720

np.random.seed(42)

def create_new_object(frame_w, frame_h):
    cx = np.random.uniform(0.1 * frame_w, 0.9 * frame_w)
    cy = np.random.uniform(0.1 * frame_h, 0.9 * frame_h)
    w = np.random.randint(20, 100)
    h = np.random.randint(20, 100)
    score = 0.9

    # Curved path parameters
    amplitude_x = np.random.uniform(50, 200)
    amplitude_y = np.random.uniform(50, 200)
    freq_x = np.random.uniform(0.01, 0.05)
    freq_y = np.random.uniform(0.01, 0.05)
    base_dx = np.random.uniform(-2, 2)
    base_dy = np.random.uniform(-2, 2)
    phase_x = np.random.uniform(0, 2 * np.pi)
    phase_y = np.random.uniform(0, 2 * np.pi)

    # Assign a random color for the object and its trail
    color = np.random.rand(3,)  # RGB tuple

    # Random stop mechanism
    stop_start_frame = np.random.randint(100, 300)  # First stop after 100–300 frames
    stop_duration = np.random.randint(20, 100)     # Stops for 20–100 frames

    return {
        'box': np.array([cx - w/2, cy - h/2, cx + w/2, cy + h/2, score], dtype=float),
        'initial_center': np.array([cx, cy]),
        'amplitude_x': amplitude_x,
        'amplitude_y': amplitude_y,
        'freq_x': freq_x,
        'freq_y': freq_y,
        'phase_x': phase_x,
        'phase_y': phase_y,
        'base_dx': base_dx,
        'base_dy': base_dy,
        'color': color,
        'trail_points': [],  # Store trail points
        'stop_start_frame': stop_start_frame,
        'stop_duration': stop_duration,
        'stop_offset': 0,  # Tracks the cumulative stop offset
        'is_stopped': False,
    }

# Initialize objects
objects = [create_new_object(frame_w, frame_h) for _ in range(num_objects)]

# Initialize OCSort
maxDisappearedTime = 1.0
min_hits = 3
ocsort = OCSort(
    det_thresh=0.3,
    iou_threshold=0.3,
    max_age=maxDisappearedTime,
    min_hits=min_hits,
    delta_t=3,
    use_byte=False,
    next_object_id=0
)

# Visualization setup
fig, ax = plt.subplots()
plt.ion()
ax.set_xlim(0, frame_w)
ax.set_ylim(0, frame_h)
ax.set_title("Object Bounding Boxes and Trails")

update_times = []

# Simulation loop
for frame_idx in range(num_frames):
    # Update object positions
    boxes = []
    for obj in objects:
        # Handle stopping and resuming motion
        if obj['is_stopped']:
            # Increment stop offset while the object is stopped
            obj['stop_offset'] += 1
            # Check if the stop duration has passed
            if frame_idx - obj['stop_start_frame'] >= obj['stop_duration']:
                obj['is_stopped'] = False
                obj['stop_start_frame'] = frame_idx + np.random.randint(200, 500)
                obj['stop_duration'] = np.random.randint(20, 100)
        else:
            # Check if the object should stop
            if frame_idx == obj['stop_start_frame']:
                obj['is_stopped'] = True

        # Only update positions if the object is not stopped
        if not obj['is_stopped']:
            adjusted_frame = frame_idx - obj['stop_offset']
            cx = (obj['initial_center'][0]
                  + obj['base_dx'] * adjusted_frame
                  + obj['amplitude_x'] * np.sin(obj['freq_x'] * adjusted_frame + obj['phase_x']))
            cy = (obj['initial_center'][1]
                  + obj['base_dy'] * adjusted_frame
                  + obj['amplitude_y'] * np.cos(obj['freq_y'] * adjusted_frame + obj['phase_y']))

            w = obj['box'][2] - obj['box'][0]
            h = obj['box'][3] - obj['box'][1]

            x1 = cx - w/2
            y1 = cy - h/2
            x2 = cx + w/2
            y2 = cy + h/2

            obj['box'][:4] = [x1, y1, x2, y2]

            # Update trail points
            obj['trail_points'].append((cx, cy))

        boxes.append(obj['box'])

    boxes = np.array(boxes, dtype=float)

    # OCSort update
    yolo_results = [(0, 0.9, 0) for _ in range(len(boxes))]
    img_info = (frame_h, frame_w)
    img_size = (frame_h, frame_w)
    start_time = time.perf_counter()
    tracks, _, _, _ = ocsort.update(
        boxes,
        img_info,
        img_size,
        frame_idx,
        track_static_yolo_detections=False,
        yolo_results=yolo_results
    )
    elapsed_time = (time.perf_counter() - start_time) * 1000
    update_times.append(elapsed_time)
    print(f'update time: {elapsed_time:.1f} ms')

    # Remove objects that leave the screen and replace them
    objects_to_keep = []
    for obj in objects:
        x1, y1, x2, y2 = obj['box'][:4]
        if 0 <= x1 <= frame_w and 0 <= y1 <= frame_h and 0 <= x2 <= frame_w and 0 <= y2 <= frame_h:
            objects_to_keep.append(obj)  # Keep objects inside the screen
        else:
            objects.append(create_new_object(frame_w, frame_h))  # Replace exiting object

    objects = objects_to_keep  # Update objects list with only valid ones

    # Plot the bounding boxes and trails
    ax.clear()
    ax.set_xlim(0, frame_w)
    ax.set_ylim(0, frame_h)
    ax.set_title(f"Frame {frame_idx} - Curved Object Trajectories")

    for track in tracks:
        # Extract the bounding box and object ID
        x1, y1, x2, y2, obj_id = track[:5]

        # Find the corresponding object for the track
        matched_obj = None
        for obj in objects:
            if np.isclose(obj['box'][0], x1, atol=5) and np.isclose(obj['box'][1], y1, atol=5):
                matched_obj = obj
                break

        if matched_obj:
            # Add a rectangle for the bounding box in the object's color
            rect = Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor=matched_obj['color'])
            ax.add_patch(rect)

            # Add the object ID as text above the bounding box
            ax.text(
                x1, y1,  # Position the text slightly above the bounding box
                f"{int(obj_id)}",  # Convert object ID to integer for display
                color=matched_obj['color'], fontsize=8, weight='bold'
            )

            # Draw the trail for the object
            ax.plot(
                [p[0] for p in matched_obj['trail_points']],
                [p[1] for p in matched_obj['trail_points']],
                color=matched_obj['color'],
                linewidth=1
            )

    plt.pause(0.001)

# Print overall statistics
print("\n--- Timing Statistics ---")
print(f"Average update time: {np.mean(update_times[1:]):.3f} ms")
print(f"Max update time: {np.max(update_times[1:]):.3f} ms")
print(f"Min update time: {np.min(update_times[1:]):.3f} ms")
