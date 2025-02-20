import cv2
from ultralytics import YOLO
import os
from concurrent.futures import ThreadPoolExecutor
import glob
import torch

# Load the YOLOv8 model
model = YOLO("/home/cma/capture/last_p2s_12_7.pt")

def process_image(img_path, output_dir_with_bbox):
    # Clear GPU cache
    torch.cuda.empty_cache()
    # Reset GPU device
    torch.cuda.reset_peak_memory_stats()

    # Load the image
    print("Processing:", img_path)
    img = cv2.imread(img_path)
    height, width, _ = img.shape

    # Run YOLOv8 inference
    results = model.predict(img, stream=True, conf=0.6)
    
    try:
        # Iterate through the detected objects
        for idx, result in enumerate(results):
            boxes = result.boxes
            
            if len(boxes) > 0:
                # Flag to check if class 0 is detected
                class_0_detected = False
                
                # Create a copy of the original image for drawing bounding boxes
                img_with_bbox = img.copy()
                
                for box in boxes:
                    cls = int(box.cls)
                    
                    # Check if the class is 0
                    if cls == 0:
                        class_0_detected = True
                        
                        # Draw bounding box
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        cv2.rectangle(img_with_bbox, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        
                
                # If class 0 is detected, save the image with bounding boxes
                if class_0_detected:
                    base_name = os.path.splitext(os.path.basename(img_path))[0]
                    save_path = os.path.join(output_dir_with_bbox, f"{base_name}_bbox.jpg")
                    cv2.imwrite(save_path, img_with_bbox)
    
    except Exception as e:
        print(f"Failed to process {img_path}: {str(e)}")

def main():
    input_dir = os.path.expanduser("~/classifier_data/goal_crop_refined3")
    output_dir_with_bbox = os.path.expanduser("~/classifier_data/goal_with_bbox")
    
    # Ensure output directory exists
    os.makedirs(output_dir_with_bbox, exist_ok=True)
    
    # Get all image files in the input directory
    image_files = glob.glob(os.path.join(input_dir, "*.jpg")) + glob.glob(os.path.join(input_dir, "*.png"))
    
    # Process images using ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=6) as executor:
        # Submit tasks for each image
        futures = [executor.submit(process_image, img_path, output_dir_with_bbox)
                   for img_path in image_files]
        
        # Wait for all tasks to complete
        for future in futures:
            future.result()

if __name__ == "__main__":
    main()