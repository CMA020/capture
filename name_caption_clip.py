import os
from concurrent.futures import ThreadPoolExecutor
import threading
import time

# Thread-safe print function
print_lock = threading.Lock()
def safe_print(message):
    with print_lock:
        print(message)

# Thread-safe file writing
file_locks = {}
def get_file_lock(filename):
    if filename not in file_locks:
        file_locks[filename] = threading.Lock()
    return file_locks[filename]

def process_directory(args):
    root, files, base_dir, output_dir = args
    # Skip the base directory itself
    if root == base_dir:
        return
    
    # Get the subdirectory name (this will be used as the caption)
    subdir_name = os.path.basename(root)
    
    # Filter for image files
    image_files = [f for f in files if f.lower().endswith(('.png', '.jpg', '.jpeg', '.gif', '.bmp'))]
    
    if not image_files:
        return
    
    # Create output filename based on subdirectory name
    output_filename = f"{subdir_name}.txt"
    output_path = os.path.join(output_dir, output_filename)
    
    # Get the lock for this file
    file_lock = get_file_lock(output_path)
    
    # Write to the output file
    with file_lock:
        with open(output_path, 'a') as f:
            for image_file in image_files:
                # Write the full path to the image file relative to the base directory
                relative_path = os.path.relpath(os.path.join(root, image_file), base_dir)
                f.write(f"{relative_path} {subdir_name}\n")
    
    safe_print(f"Processed {subdir_name}: added {len(image_files)} images to {output_path}")
    return len(image_files)

def create_caption_files(base_dir, output_dir):
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Gather all directory information first
    dir_info = []
    for root, _, files in os.walk(base_dir):
        dir_info.append((root, files, base_dir, output_dir))
    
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
    safe_print(f"Output text files have been created in: {output_dir}")

def main():
    # Base directory containing image subdirectories
    base_directory = "/home/cma/Downloads/archive(1)/animals/animals"
    
    # Directory where text files will be created
    output_directory = "/home/cma/Downloads/archive(1)/animals/animals"
    
    create_caption_files(base_directory, output_directory)

if __name__ == "__main__":
    main()