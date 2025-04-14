import os
from pathlib import Path

# Paths
FIRST_LABEL_DIR = '/home/cma/Downloads/capture_yolo.v7i.yolov7pytorch/train/labels_post'
SECOND_LABEL_DIR = '/home/cma/Downloads/capture_yolo.v7i.yolov7pytorch/train/labels_ball'
OUTPUT_LABEL_DIR = '/home/cma/Downloads/capture_yolo.v7i.yolov7pytorch/train/labels_combined'

# Create output directory if it doesn't exist
os.makedirs(OUTPUT_LABEL_DIR, exist_ok=True)

def combine_label_files():
    # Get list of all txt files in the first directory
    first_dir_files = [f for f in os.listdir(FIRST_LABEL_DIR) if f.endswith('.txt')]
    
    # Process each file from the first directory
    for filename in first_dir_files:
        first_file_path = os.path.join(FIRST_LABEL_DIR, filename)
        second_file_path = os.path.join(SECOND_LABEL_DIR, filename)
        output_file_path = os.path.join(OUTPUT_LABEL_DIR, filename)
        
        # Initialize with content from first file
        combined_content = []
        
        # Read content from first file
        with open(first_file_path, 'r') as f:
            combined_content.extend(f.readlines())
        
        # Check if the corresponding file exists in the second directory
        if os.path.exists(second_file_path):
            # Read and append content from second file
            with open(second_file_path, 'r') as f:
                combined_content.extend(f.readlines())
        
        # Write combined content to output file
        with open(output_file_path, 'w') as f:
            f.writelines(combined_content)
    
    # Also check for files in second directory that don't exist in first directory
    second_dir_files = set(f for f in os.listdir(SECOND_LABEL_DIR) if f.endswith('.txt'))
    first_dir_files_set = set(first_dir_files)
    
    # Find files unique to the second directory
    unique_to_second = second_dir_files - first_dir_files_set
    
    # Process files that only exist in the second directory
    for filename in unique_to_second:
        second_file_path = os.path.join(SECOND_LABEL_DIR, filename)
        output_file_path = os.path.join(OUTPUT_LABEL_DIR, filename)
        
        # Simply copy the file from second directory to output
        with open(second_file_path, 'r') as src, open(output_file_path, 'w') as dst:
            dst.writelines(src.readlines())

def main():
    combine_label_files()
    print(f"Label files combined successfully! Output saved to {OUTPUT_LABEL_DIR}")

if __name__ == '__main__':
    main()