import cv2
from ultralytics import YOLO
import os
from concurrent.futures import ThreadPoolExecutor
import glob
import torch
import shutil
import torch

# Clear GPU cache

# Load the YOLOv8 model
# model = YOLO("/home/cma/capture/last_1920_FB_2_26.pt")
model = YOLO("/home/cma/capture/last_p2s_12_7.pt")

def process_image(img_path, output_dir, no_prediction_dir): 
    torch.cuda.empty_cache()

# Reset GPU device
    torch.cuda.reset_peak_memory_stats()    
    # Load the image
    print("Processing:", img_path)
    img = cv2.imread(img_path)
    height, width, _ = img.shape

    # Run YOLOv8 inference
    results = model.predict(img, stream=True, conf=0.6)
    prediction_made = False

    try:
        # Iterate through the detected objects
        for idx, result in enumerate(results):
            boxes = result.boxes
            if len(boxes) > 0:
                for box in boxes:
                    cls = int(box.cls)
                    # Only process if class is 1
                    if cls == 1:
                        prediction_made = True
                        x1 = int(box.xyxy[0][0])
                        y1 = int(box.xyxy[0][1])
                        x2 = int(box.xyxy[0][2])
                        y2 = int(box.xyxy[0][3])
                        
                        # Calculate expanded bounding box
                        h = y2 - y1
                        w = x2 - x1
                        x1 = max(0, int(x1 - (w*0.57)))
                        y1 = max(0, int(y1 - (h*0.4)))
                        x2 = min(width, int(x2 + (w*0.57)))
                        y2 = min(height, int(y2 + (h*0.4)))

                        # Crop the image within the modified bounding box
                        cropped_img = img[y1:y2, x1:x2]

                        # Generate a unique filename for the cropped image
                        base_name = os.path.splitext(os.path.basename(img_path))[0]
                        save_path = os.path.join(output_dir, f"{base_name}_cropped_{idx}.jpg")
                        cv2.imwrite(save_path, cropped_img)
                    # Skip other classes - no need for else clause as we just continue the loop

        if not prediction_made:
            # Copy the original image to the no_prediction folder if no class 1 detections were found
            shutil.copy(img_path, no_prediction_dir)

    except Exception as e:
        print(f"Failed to process {img_path}: {str(e)}")

def main():
    input_dir = os.path.expanduser("/home/cma/Downloads/classification_refined_2.v1i.clip/train/nogoal")
    output_dir = os.path.expanduser("~/classifier_data/nogoal_crop_refined3")
    no_prediction_dir = os.path.expanduser("~/classifier_data/no_prediction")

    # Ensure output directories exist
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(no_prediction_dir, exist_ok=True)

    # Get all image files in the input directory
    image_files = glob.glob(os.path.join(input_dir, "*.jpg")) + glob.glob(os.path.join(input_dir, "*.png"))

    # Process images using ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=8) as executor:
        # Fix: Pass all required arguments to process_image
        futures = [executor.submit(process_image, img_path, output_dir, no_prediction_dir) 
                  for img_path in image_files]
        
        # Wait for all tasks to complete
        for future in futures:
            future.result()

if __name__ == "__main__":
    main()