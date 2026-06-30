import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from scipy.spatial import distance

# Function to compute IoU
def compute_iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    interArea = max(0, xB - xA) * max(0, yB - yA)
    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    iou = interArea / float(boxAArea + boxBArea - interArea)
    return iou

# Function to compute pairwise IoU
def pairwise_iou(boxesA, boxesB):
    iou_matrix = np.zeros((len(boxesA), len(boxesB)))
    for i, boxA in enumerate(boxesA):
        for j, boxB in enumerate(boxesB):
            iou_matrix[i, j] = compute_iou(boxA, boxB)
    return iou_matrix

# Function to compute combined metric
def combined_metric(centroidsA, centroidsB, boxesA, boxesB, alpha):
    euclidean_distances = distance.cdist(centroidsA, centroidsB, metric='euclidean')
    iou_matrix = pairwise_iou(boxesA, boxesB)
    max_dist = np.max(euclidean_distances)
    normalized_distances = euclidean_distances / max_dist
    combined_scores = alpha * normalized_distances + (1 - alpha) * (1 - iou_matrix)
    return combined_scores

# Function to generate bounding boxes
def generate_bounding_boxes_with_centroids(num_boxes, centroid_range, size_range):
    boxes = []
    centroids = []
    for _ in range(num_boxes):
        cx = np.random.uniform(centroid_range[0], centroid_range[1])
        cy = np.random.uniform(centroid_range[0], centroid_range[1])
        width = np.random.uniform(size_range[0], size_range[1])
        height = np.random.uniform(size_range[0], size_range[1])
        x1 = cx - width / 2
        y1 = cy - height / 2
        x2 = x1 + width
        y2 = y1 + height
        boxes.append([x1, y1, x2, y2])
        centroids.append([cx, cy])
    return np.array(boxes), np.array(centroids)

# Function to plot bounding boxes and IoU values
def plot_boxes_with_iou(boxesA, boxesB, iou_matrix):
    fig, ax = plt.subplots(1, 1, figsize=(12, 8))

    for i, box in enumerate(boxesA):
        x1, y1, x2, y2 = box
        rect = Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=2, edgecolor='r', facecolor='none')
        ax.add_patch(rect)
        ax.text(x1, y1, f'BoxA{i}', color='r', fontsize=12)

    for j, box in enumerate(boxesB):
        x1, y1, x2, y2 = box
        rect = Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=2, edgecolor='b', facecolor='none')
        ax.add_patch(rect)
        ax.text(x1, y1, f'BoxB{j}', color='b', fontsize=12)

    for i in range(len(boxesA)):
        for j in range(len(boxesB)):
            xA = (boxesA[i][0] + boxesA[i][2]) / 2
            yA = (boxesA[i][1] + boxesA[i][3]) / 2
            xB = (boxesB[j][0] + boxesB[j][2]) / 2
            yB = (boxesB[j][1] + boxesB[j][3]) / 2
            ax.text((xA + xB) / 2, (yA + yB) / 2, f'{iou_matrix[i, j]:.2f}', color='black', fontsize=10, ha='center')

    ax.set_xlim(0, 15)
    ax.set_ylim(0, 15)
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_title('Bounding Boxes and IoU')
    plt.show()


# Generate example data
boxesA, centroidsA = generate_bounding_boxes_with_centroids(2, (1, 10), (1, 5))
boxesB, centroidsB = generate_bounding_boxes_with_centroids(3, (1, 10), (1, 5))

# Compute combined metric
# alpha = 0 --> score is only IoU
# alpha = 1 --> score is only Euclidean distance (max distance in normalized to 1)
# alpha = 0.5 --> score is blend half from each method
scores = combined_metric(centroidsA, centroidsB, boxesA, boxesB, alpha=0.5)

print("Combined scores:\n", scores)
print("Shape of scores:", scores.shape)

# Plot the bounding boxes and IoU values
iou_matrix = pairwise_iou(boxesA, boxesB)
plot_boxes_with_iou(boxesA, boxesB, iou_matrix)
