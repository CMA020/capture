import os

# Specify the folder path
folder_path = '/home/cma/classifier_data/nogoal_crop'

# Get the folder name
folder_name = os.path.basename(folder_path)

# Loop through all the files in the folder
for filename in os.listdir(folder_path):
    # Check if the file is an image (you can add more image types if needed)
    if filename.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.gif', '.tiff')):
        # Split the file name and extension
        name, ext = os.path.splitext(filename)

        # Create the new name by appending the folder name
        new_name = f"{name}_{folder_name}.jpg"

        # Build the full file paths
        old_file = os.path.join(folder_path, filename)
        new_file = os.path.join(folder_path, new_name)

        # Rename the file
        os.rename(old_file, new_file)

        print(f"Renamed: {filename} -> {new_name}")
