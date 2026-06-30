import os
import zipfile
import cv2
import numpy as np
from tqdm import tqdm
import random

# Paths
base_path = "/home/eliran/Downloads"
images_zip = os.path.join(base_path, "Images.zip")
masks_zip = os.path.join(base_path, "Segmentation_Masks.zip")
output_dir = os.path.join(base_path, "yolo_dataset")

# Class mapping (color to class ID)
class_mapping = {
    3: 0,  # Obstacle
    4: 1,  # Living Obstacle
}

# Classes to retain
retain_classes = {3, 4}  # Obstacle and Living Obstacle

# Create output directories
os.makedirs(os.path.join(output_dir, "images"), exist_ok=True)
os.makedirs(os.path.join(output_dir, "labels"), exist_ok=True)

# Extract zip files
def extract_zip(zip_path, extract_to):
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(extract_to)


extract_zip(images_zip, base_path)
extract_zip(masks_zip, base_path)

# Paths to extracted folders
images_dir = os.path.join(base_path, "Images")
masks_dir = os.path.join(base_path, "Segmentation_Masks")

# Function to test bounding boxes
def check_yolo_dataset(image_dir, label_dir, output_dir, num_samples=100):
    """
    Verify YOLO dataset by visualizing bounding boxes.
    Args:
        image_dir (str): Directory containing YOLO images.
        label_dir (str): Directory containing YOLO labels.
        output_dir (str): Directory to save images with bounding boxes.
        num_samples (int): Number of images to sample and visualize.
    """
    os.makedirs(output_dir, exist_ok=True)

    # Define unique colors for each class
    class_colors = {
        0: (255, 0, 0),     # Red for class 0
        1: (0, 255, 0),     # Green for class 1
    }

    # Get all images in the directory
    image_files = [f for f in os.listdir(image_dir) if f.endswith(('.jpg', '.png'))]
    sampled_images = random.sample(image_files, min(num_samples, len(image_files)))

    for image_name in sampled_images:
        image_path = os.path.join(image_dir, image_name)
        label_path = os.path.join(label_dir, os.path.splitext(image_name)[0] + ".txt")
        output_image_path = os.path.join(output_dir, image_name)

        # Read image
        image = cv2.imread(image_path)
        if image is None:
            print(f"Error loading image: {image_path}")
            continue

        # Read label file
        if not os.path.exists(label_path):
            # saving background image (no annotations)
            cv2.imwrite(output_image_path, image)
            continue

        with open(label_path, 'r') as f:
            annotations = f.readlines()

        # Draw bounding boxes on the image
        for annotation in annotations:
            parts = annotation.strip().split()
            if len(parts) < 5:
                print(f"Invalid label format in file: {label_path}")
                continue

            class_id, x_center, y_center, box_width, box_height = map(float, parts)
            class_id = int(class_id)

            # Calculate bounding box coordinates
            img_height, img_width = image.shape[:2]
            x1 = int((x_center - box_width / 2) * img_width)
            y1 = int((y_center - box_height / 2) * img_height)
            x2 = int((x_center + box_width / 2) * img_width)
            y2 = int((y_center + box_height / 2) * img_height)

            # Get unique color for the class
            color = class_colors.get(class_id, (255, 255, 255))  # Default to white if class ID is out of range

            # Draw rectangle and label
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
            cv2.putText(image, f"{class_id}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        # Save the annotated image
        cv2.imwrite(output_image_path, image)

    print(f"Annotated images saved to {output_dir}")


# Function to convert mask to YOLO annotations
def mask_to_yolo_instance(mask, image_shape):
    annotations = []
    height, width = image_shape[:2]

    # Each unique color in the mask represents a separate instance
    unique_colors = np.unique(mask.reshape(-1, mask.shape[2]), axis=0)

    for instance_color in unique_colors:
        color_value = instance_color[0]

        binary_mask = (mask[:, :, 0] == color_value).astype(np.uint8)

        # Find contours to extract bounding boxes
        contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            x_center = (x + w / 2) / width
            y_center = (y + h / 2) / height
            box_width = w / width
            box_height = h / height

            # Map the instance color to a class ID
            class_id = class_mapping.get(color_value, None)
            if class_id is not None and color_value in retain_classes:
                annotations.append(f"{class_id} {x_center} {y_center} {box_width} {box_height}")
    return annotations


# Create yolo dataset from instance segmentation map
# https://github.com/uml-marine-robotics/MassMIND?tab=readme-ov-file
image_names = os.listdir(images_dir)
for image_name in tqdm(image_names, desc="Processing images", unit="image"):
    if image_name.endswith((".jpg", ".png")):
        image_path = os.path.join(images_dir, image_name)
        mask_path = os.path.join(masks_dir, image_name)

        # Skip if mask does not exist
        if not os.path.exists(mask_path):
            print(f"Mask for {image_name} not found. Skipping.")
            continue

        # Load image and mask
        image = cv2.imread(image_path)
        mask = cv2.imread(mask_path)

        # Generate YOLO annotations
        annotations = mask_to_yolo_instance(mask, image.shape)

        # Save image to output folder
        output_image_path = os.path.join(output_dir, "images", image_name)
        cv2.imwrite(output_image_path, image)

        # Save annotations to .txt file
        if annotations:
            annotation_file = os.path.join(output_dir, "labels", f"{os.path.splitext(image_name)[0]}.txt")
            with open(annotation_file, 'w') as f:
                f.write("\n".join(annotations))


# Verify the bounding boxes
verification_output_dir = os.path.join(output_dir, "verification")
check_yolo_dataset(
    image_dir=os.path.join(output_dir, "images"),
    label_dir=os.path.join(output_dir, "labels"),
    output_dir=verification_output_dir,
    num_samples=100
)
