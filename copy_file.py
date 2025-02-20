import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from functools import partial

def copy_image(src_dir, dst_dir, filename):
    src_path = os.path.join(src_dir, filename)
    dst_path = os.path.join(dst_dir, filename)
    shutil.copy2(src_path, dst_path)
    print(f"Copied: {filename}")

def copy_images_threaded(src_dir, dst_dir):
    # Ensure destination directory exists
    os.makedirs(dst_dir, exist_ok=True)

    # Get all image files from the source directory
    image_files = [f for f in os.listdir(src_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.gif', '.bmp', '.tiff'))]

    # Create a partial function with fixed src_dir and dst_dir
    copy_func = partial(copy_image, src_dir, dst_dir)

    # Use ThreadPoolExecutor with default max_workers
    with ThreadPoolExecutor() as executor:
        executor.map(copy_func, image_files)

    print(f"Finished copying {len(image_files)} images.")

# Use the provided source and target directories
src_directory = '/home/cma/classifier_data/nogoal_crop_refined2'
dst_directory = '/home/cma/classifier_data/images_refined'

copy_images_threaded(src_directory, dst_directory)