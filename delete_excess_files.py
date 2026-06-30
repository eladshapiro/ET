import os
import random
import shutil


def delete_excess_files(directory_path, num_files_to_keep):
    # Check if the directory exists
    if not os.path.exists(directory_path):
        print(f"Error: Directory '{directory_path}' not found.")
        return

    # Get the list of files in the directory
    all_files = os.listdir(directory_path)

    # Ensure the number of files to keep is not greater than the total number of files
    num_files_to_keep = min(num_files_to_keep, len(all_files))

    # Randomly select files to keep
    files_to_keep = random.sample(all_files, num_files_to_keep)

    # Delete the remaining files
    for file_name in all_files:
        file_path = os.path.join(directory_path, file_name)
        try:
            if os.path.isfile(file_path) and file_name not in files_to_keep:
                os.remove(file_path)
                print(f"Deleted: {file_path}")
        except Exception as e:
            print(f"Error deleting {file_path}: {e}")


if __name__ == "__main__":
    # Input: Directory path
    directory_path = '/home/eliran/Desktop/anomalyResults/outResults/realTime/Dataset/Ch_0/test/Vehicle'

    print()
    print(f'Delete from folder: {directory_path}')

    # Input: Number of files to keep
    num_files_to_keep = int(input("Enter the number of files to keep: "))

    # Call the function to delete excess files
    delete_excess_files(directory_path, num_files_to_keep)
