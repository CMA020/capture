import os
import shutil
from concurrent.futures import ThreadPoolExecutor

# Specify the sourcnoe and destination folders
source_folder = '/home/cma/classifier_data/nogoal_crop_refined3'
destination_folder = '/home/cma/classifier_data/images_ref2'

# Ensure the destination folder exists
if not os.path.exists(destination_folder):
    os.makedirs(destination_folder)

# Function to move a file
def move_file(filename):
    source_file = os.path.join(source_folder, filename)
    destination_file = os.path.join(destination_folder, filename)
    
    # Move the file
    shutil.copy(source_file, destination_file)
    print(f"Moved: {filename}")

# Get a list of files in the source folder
files = os.listdir(source_folder)

# Define the number of workers for ThreadPoolExecutor
max_workers = 8

# Use ThreadPoolExecutor to move files concurrently
with ThreadPoolExecutor(max_workers=max_workers) as executor:
    # Submit tasks to the executor to move each file
    executor.map(move_file, files)

print("All files have been moved successfully.")
