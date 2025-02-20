import os
from concurrent.futures import ThreadPoolExecutor
import threading
import time

# Thread-safe print function
print_lock = threading.Lock()
file_lock = threading.Lock()

def safe_print(message):
    with print_lock:
        print(message)

def process_directory(args):
    root, files, base_dir, output_file = args
    
    # Skip the base directory itself
    if root == base_dir:
        return
    
    # Get the subdirectory name (this will be used as the caption)
    subdir_name = os.path.basename(root)
    
    # Filter for image files
    image_files = [f for f in files if f.lower().endswith(('.png', '.jpg', '.jpeg', '.gif', '.bmp'))]
    
    if not image_files:
        return
    
    # Write to the output file
    with file_lock:
        with open(output_file, 'a') as f:
            for image_file in image_files:
                f.write(f"{image_file} {subdir_name}\n")
    
    safe_print(f"Processed {subdir_name}: added {len(image_files)} images")
    return len(image_files)

def create_caption_file(base_dir, output_file):
    # Create an empty output file
    with open(output_file, 'w') as f:
        pass
    
    # Gather all directory information first
    dir_info = []
    for root, _, files in os.walk(base_dir):
        dir_info.append((root, files, base_dir, output_file))
    
    total_images = 0
    start_time = time.time()
    
    # Process directories in parallel
    with ThreadPoolExecutor(max_workers=8) as executor:
        results = list(executor.map(process_directory, dir_info))
    
    # Sum up total images processed
    total_images = sum(filter(None, results))
    
    end_time = time.time()
    safe_print(f"\nProcessing complete!")
    safe_print(f"Total images processed: {total_images}")
    safe_print(f"Time taken: {end_time - start_time:.2f} seconds")
    safe_print(f"Output file has been created: {output_file}")

def main():
    # Base directory containing image subdirectories
    base_directory = "/home/cma/classifier_data/test_dataset"
    
    # Output file path
    output_file = os.path.join(base_directory, "data.txt")
    
    create_caption_file(base_directory, output_file)

if __name__ == "__main__":
    main()