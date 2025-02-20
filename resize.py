import os
from PIL import Image
from concurrent.futures import ThreadPoolExecutor

# Folder containing the images
folder = "/home/cma/Downloads/Tyre/Interior_Spare_Wheel"

# Resize dimensions
new_size = (640, 640)

def resize_image(filename):
    """Function to resize a single image."""
    img_path = os.path.join(folder, filename)
    img = Image.open(img_path)
    
    # Resize the image
    img_resized = img.resize(new_size)
    
    # Overwrite the original image
    img_resized.save(img_path)
    
    print(f"{filename} resized to {new_size} and overwritten.")

# Get list of all image files in the folder
image_files = [f for f in os.listdir(folder) if f.endswith((".jpg", ".jpeg", ".png", ".bmp", ".gif"))]

# Use ThreadPoolExecutor to resize images in parallel
with ThreadPoolExecutor() as executor:
    # Map the resize function to each image file
    executor.map(resize_image, image_files)

print("All images resized to 640x640 and overwritten in the same folder.")
