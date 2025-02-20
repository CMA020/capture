import os

# Specify the folder path
folder_path = '/home/cma/classifier_data/nogoal_crop'

# Specify the caption you want for all the images
caption = "football outside footballpost"

# Specify the output text file path
output_file = '/home/cma/classifier_data/data.txt'

# Open the text file in write mode
with open(output_file, 'a') as file:
    # Loop through all the files in the folder
    for filename in os.listdir(folder_path):
        # Check if the file is an image (you can add more image types if needed)
        if filename.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.gif', '.tiff')):
            # Write the image name and caption to the file
            file.write(f"{filename}  {caption}\n")

print(f"Captions appended to {output_file}")
