import os
import json

def create_or_update_json(folder_path, output_file):
    # Check if the output file already exists
    if os.path.exists(output_file):
        with open(output_file, 'r') as f:
            data = json.load(f)
    else:
        data = {}

    # Get all image files from the folder
    image_files = [f for f in os.listdir(folder_path) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.gif'))]

    # Add or update entries for each image
    for image_file in image_files:
        if image_file not in data:
            data[image_file] = [
                "white or yellow sphere  inside net",
                "ball inside footballpost",            
                "goal"
            ]

    # Write the updated data back to the JSON file
    with open(output_file, 'w') as f:
        json.dump(data, f, indent=2)

    print(f"JSON file has been created/updated at: {output_file}")

# Example usage
folder_path = '/home/cma/classifier_data/goal_crop_refined3'
output_file = 'capture_tune_refined3.json'

create_or_update_json(folder_path, output_file)