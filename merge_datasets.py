import os
import shutil
import tkinter as tk
from tkinter import filedialog
from datetime import datetime
import pandas as pd


class SubfolderSelector:
    def __init__(self, root):
        self.root = root
        self.root.title("Subfolder Selector")

        self.selected_subfolders = []

        # Get subfolders
        self.subfolders = self.get_subfolders()

        # Create listbox to display subfolders
        self.listbox = tk.Listbox(root, selectmode=tk.MULTIPLE, width=50)
        for folder in self.subfolders:
            self.listbox.insert(tk.END, folder)
        self.listbox.pack(pady=10)

        # Create buttons
        btn_select = tk.Button(root, text="Select", command=self.select_subfolders)
        btn_select.pack(side=tk.BOTTOM, pady=10)

    def get_subfolders(self):
        with open('basePath.txt', 'r') as file:
            mainFolder = file.readline().strip()

        base_path = os.path.join(mainFolder, 'outResults/Datasets')

        # Specify the directory path
        self.directory_path = filedialog.askdirectory(title="Select Main Folder", initialdir=base_path)

        # Get subfolders using os module and sort them
        subfolders = sorted([f.name for f in os.scandir(self.directory_path) if f.is_dir()])

        return subfolders

    def select_subfolders(self):
        # Get selected indices
        selected_indices = self.listbox.curselection()

        # Get corresponding subfolders
        self.selected_subfolders = [os.path.join(self.directory_path, self.subfolders[index]) for index in
                                    selected_indices]

        # Display selected subfolders
        # print("Selected Subfolders:")
        # for subfolder in self.selected_subfolders:
        #     print(subfolder)

        self.root.destroy()


def merge_folders(datasetFolder, selected_folders, current_datetime):
    suffix = -1
    motion_modality_df_list = []
    for parent_folder in selected_folders:

        for root, dirs, files in os.walk(parent_folder):
            if 'motion_modality.csv' in files:
                file_path = os.path.join(root, 'motion_modality.csv')
                motion_modality_df_list.append(pd.read_csv(file_path))
                print(f'Mering motion_modality from {file_path}')

        suffix += 1
        subfolders = [f for f in os.listdir(parent_folder) if os.path.isdir(os.path.join(parent_folder, f))]
        for subfolder in subfolders:
            if subfolder in ['train', 'test']:

                a = os.path.join(parent_folder, subfolder)

                class_subfolders = [f for f in os.listdir(a) if os.path.isdir(os.path.join(a, f))]

                for class_folder in class_subfolders:

                    source_path = os.path.join(parent_folder, subfolder, class_folder)
                    destination_path = os.path.join(datasetFolder, current_datetime, subfolder, class_folder)

                    print(f'Mering folder {source_path}')

                    if not os.path.exists(destination_path):
                        os.makedirs(destination_path)

                    for root, dirs, files in os.walk(source_path):
                        for file in files:
                            source_file_path = os.path.join(root, file)
                            destination_file_path = os.path.join(destination_path, file)

                            # Add a suffix if the file already exists to prevent overwrite
                            while os.path.exists(destination_file_path):
                                base, ext = os.path.splitext(file)
                                file = f"{base}_{suffix}{ext}"
                                destination_file_path = os.path.join(destination_path, file)

                            shutil.copy2(source_file_path, destination_file_path)

    merged_motion_df = pd.concat(motion_modality_df_list, ignore_index=True)
    destination_file_path = os.path.join(datasetFolder, current_datetime, 'motion_modality.csv')
    os.makedirs(os.path.dirname(destination_file_path), exist_ok=True)
    merged_motion_df.to_csv(destination_file_path, index=False)  # save without index


def browse_folders():
    current_datetime = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    with open('basePath.txt', 'r') as file:
        mainFolder = file.readline().strip()

    folderName = 'realTime'
    resultsDir = os.path.join(mainFolder, 'outResults', folderName)
    datasetFolder = os.path.join(resultsDir, 'Dataset')

    root = tk.Tk()

    # Use the SubfolderSelector class to select subfolders
    app = SubfolderSelector(root)

    # Run the Tkinter main loop until the window is closed
    root.mainloop()

    # After the Tkinter window is closed, proceed with merging
    if app.selected_subfolders:
        merge_folders(datasetFolder, app.selected_subfolders, current_datetime)
        print(f"\nFolders merged successfully to {os.path.join(datasetFolder, current_datetime)}")
    else:
        print("No folders selected. Exiting.")


if __name__ == "__main__":
    browse_folders()
