import os


def add_prefix_to_files(root_folder, prefix):
    # Walk through all subdirectories and files
    for foldername, subfolders, filenames in os.walk(root_folder):
        for filename in filenames:
            # Create the full path to the file
            file_path = os.path.join(foldername, filename)

            # Extract the file's extension
            file_name, file_extension = os.path.splitext(filename)

            # Create the new file name with the prefix
            new_filename = prefix + file_name + file_extension

            # Create the full path to the new file
            new_file_path = os.path.join(foldername, new_filename)

            # Rename the file
            os.rename(file_path, new_file_path)
            print(f'Renamed: {file_path} -> {new_file_path}')


with open('basePath.txt', 'r') as file:
    mainFolder = file.readline().strip()

folderName = 'Ch_12 1hour labeled with dataset (no human)'
testFolder = os.path.join(mainFolder, 'outResults', folderName)
dataFolder = os.path.join(testFolder, 'Dataset')

# Replace 'your_root_folder' with the path to the root folder containing subfolders
# Replace 'your_prefix_' with the desired prefix
add_prefix_to_files(dataFolder, '1_hour_')
