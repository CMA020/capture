

import os
import glob

# Define the folder where your text files are located
folder_path = os.path.expanduser('~/Downloads/capture.v43i.yolov8/valid/labels')

# Get a list of all text files in the folder
text_files = glob.glob(os.path.join(folder_path, "*.txt"))

# Iterate through each text file
for file_path in text_files:
    with open(file_path, "r") as file:
        lines = file.readlines()

    # Filter lines to keep only those starting with '0'
    filtered_lines = [line for line in lines if line.strip().startswith('0')]

    # Write the filtered lines back to the file
    with open(file_path, "w") as file:
        file.writelines(filtered_lines)

print("Lines not starting with '0' have been removed from all text files in the folder.")