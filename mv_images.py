import os
import shutil
from concurrent.futures import ThreadPoolExecutor
import threading
import time
from tqdm import tqdm

# Thread-safe print and counter
print_lock = threading.Lock()
counter_lock = threading.Lock()
counter = 0

def safe_print(message):
    with print_lock:
        print(message)

def increment_counter():
    global counter
    with counter_lock:
        counter += 1

def move_image(args):
    source_path, target_dir = args
    try:
        # Generate a unique filename to prevent overwriting
        filename = os.path.basename(source_path)
        base, ext = os.path.splitext(filename)
        target_path = os.path.join(target_dir, filename)
        
        # If file already exists, append a number
        counter = 1
        while os.path.exists(target_path):
            target_path = os.path.join(target_dir, f"{base}_{counter}{ext}")
            counter += 1
        
        # Move the file
        shutil.move(source_path, target_path)
        increment_counter()
        return True
    except Exception as e:
        safe_print(f"Error moving {source_path}: {str(e)}")
        return False

def consolidate_images(source_dir, target_dir, file_types=('.jpg', '.jpeg', '.png', '.gif', '.bmp')):
    # Create target directory if it doesn't exist
    os.makedirs(target_dir, exist_ok=True)
    
    # Gather all image files
    image_files = []
    for root, _, files in os.walk(source_dir):
        for file in files:
            if file.lower().endswith(file_types):
                source_path = os.path.join(root, file)
                image_files.append((source_path, target_dir))
    
    total_files = len(image_files)
    safe_print(f"Found {total_files} image files to move")
    
    start_time = time.time()
    
    # Create a progress bar
    pbar = tqdm(total=total_files, desc="Moving files")
    
    def update_pbar(*args):
        pbar.update()
    
    # Move files in parallel
    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = [executor.submit(move_image, args) for args in image_files]
        for future in futures:
            future.add_done_callback(update_pbar)
        
        # Wait for all tasks to complete
        for future in futures:
            future.result()
    
    pbar.close()
    
    end_time = time.time()
    time_taken = end_time - start_time
    
    safe_print(f"\nProcessing complete!")
    safe_print(f"Successfully moved {counter} files")
    safe_print(f"Time taken: {time_taken:.2f} seconds")
    safe_print(f"Files have been moved to: {target_dir}")

def main():
    # Source directory containing image subdirectories
    source_directory = "/home/cma/Downloads/classification_refined.v3i.clip/train/nogoal"
    
    # Target directory where all images will be moved
    target_directory = "/home/cma/capture/data_v4/nogoal"
    
    consolidate_images(source_directory, target_directory)

if __name__ == "__main__":
    main()