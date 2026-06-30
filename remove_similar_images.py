import os
from PIL import Image
import imagehash
import numpy as np
from tqdm import tqdm


def calculate_perceptual_hash(image_path):
    """Compute perceptual hash for an image as an integer."""
    img = Image.open(image_path)
    return int(str(imagehash.phash(img)), 16)


folder = '/home/eliran/Desktop/anomalyResults/outResults/Datasets/CNN_base_theraml_dataset_wo_similarities/train'

similarity_threshold = 16

for root, _, files in os.walk(folder):
    existing_hashes = []
    for file in tqdm(files, desc=f"Processing {root}", unit="file"):

        img_path = os.path.join(root, file)
        img_hash = calculate_perceptual_hash(img_path)

        # Vectorized Hamming distance check
        if existing_hashes:
            xor = np.bitwise_xor(existing_hashes, img_hash)
            distances = np.unpackbits(xor.view(np.uint8)).reshape(xor.size, -1).sum(axis=1)
            if np.any(distances < similarity_threshold):
                os.remove(img_path)  # Delete the non-unique image
                continue  # Not unique

        # If unique, copy and store the hash
        existing_hashes.append(img_hash)  # Update the list with the new hash
