import os
import shutil
from concurrent.futures import ThreadPoolExecutor

# Source and destination directories
source_dir = '/home/cma/Downloads/capture_yolo.v7i.yolov8/train/labels'
dest_dir = '/home/cma/Downloads/capture_yolo.v7i.yolov8/train/labels2'

# Create destination directory if it doesn't exist
os.makedirs(dest_dir, exist_ok=True)

def process_file(filename):
    """
    Process a single label file, copying only lines with class 0
    """
    if not filename.endswith('.txt'):
        return
    
    source_path = os.path.join(source_dir, filename)
    dest_path = os.path.join(dest_dir, filename)
    
    # Read the source file and filter lines to ONLY include class 0
    with open(source_path, 'r') as source_file:
        # Split each line and check if the first element is exactly "0"
        lines = [line for line in source_file if line.split()[0] == '0']
    
    # If there are lines with ONLY class 0, write to destination
    if lines:
        with open(dest_path, 'w') as dest_file:
            dest_file.writelines(lines)

# Use ThreadPoolExecutor with 8 threads
def main():
    with ThreadPoolExecutor(max_workers=8) as executor:
        # Get list of files and process them in parallel
        executor.map(process_file, os.listdir(source_dir))
    
    print("Filtering and copying complete!")

if __name__ == '__main__':
    main()