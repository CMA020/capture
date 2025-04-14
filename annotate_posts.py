import os
import cv2
from ultralytics import YOLO
from concurrent.futures import ThreadPoolExecutor

# Paths
MODEL_PATH = '/home/cma/capture/last_p2s_12_7.pt'
IMAGE_DIR = '/home/cma/Downloads/capture_yolo.v7i.yolov7pytorch/train/images'
OUTPUT_LABEL_DIR = '/home/cma/Downloads/capture_yolo.v7i.yolov7pytorch/train/labels_post'

# Create output directory if it doesn't exist
os.makedirs(OUTPUT_LABEL_DIR, exist_ok=True)

# Load the YOLO model
model = YOLO(MODEL_PATH)

def process_image(filename):
    # Skip non-image files
    if not filename.lower().endswith(('.png', '.jpg', '.jpeg', '.tiff', '.bmp', '.gif')):
        return
    
    # Construct full paths
    image_path = os.path.join(IMAGE_DIR, filename)
    output_label_path = os.path.join(OUTPUT_LABEL_DIR, filename.rsplit('.', 1)[0] + '.txt')
    
    # Run inference
    results = model(image_path)
    
    # Read the image to get dimensions
    image = cv2.imread(image_path)
    height, width = image.shape[:2]
    
    # Prepare detections for class 1
    class_1_detections = []
    
    for result in results:
        boxes = result.boxes
        for box in boxes:
            # Check if the detection is class 1
            if int(box.cls[0]) == 1:
                # Convert to YOLO format: <class_id> <x_center> <y_center> <width> <height>
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                
                # Calculate center, width, and height (normalized)
                x_center = ((x1 + x2) / 2) / width
                y_center = ((y1 + y2) / 2) / height
                bbox_width = (x2 - x1) / width
                bbox_height = (y2 - y1) / height
                
                # Append detection in YOLO format
                class_1_detections.append(f"1 {x_center:.6f} {y_center:.6f} {bbox_width:.6f} {bbox_height:.6f}\n")
    
    # Write only class 1 detections to the new output file
    with open(output_label_path, 'w') as f:
        f.writelines(class_1_detections)

def main():
    # Use ThreadPoolExecutor (reduced to 1 worker as in your original code)
    with ThreadPoolExecutor(max_workers=1) as executor:
        # Process all image files
        executor.map(process_image, os.listdir(IMAGE_DIR))
    
    print("Class 1 annotation complete! Labels saved to", OUTPUT_LABEL_DIR)

if __name__ == '__main__':
    main()