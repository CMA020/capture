import cv2
from ultralytics import YOLO
import os
from multiprocessing import Pool
import glob
import shutil
import traceback

def process_image(img_path, output_dir, no_prediction_dir):
    try:
        # Load model locally to ensure thread/process safety
        local_model = YOLO("/home/cma/capture/last_p2s_12_7.pt")
        
        print(f"Processing: {img_path}")
        
        # Read image with error handling
        img = cv2.imread(img_path)
        if img is None:
            print(f"Failed to read image: {img_path}")
            return
        
        height, width, _ = img.shape
        
        # Run YOLOv8 inference
        results = local_model.predict(img, stream=True, conf=0.6)
        prediction_made = False
        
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
                    
        if not prediction_made:
            # Copy the original image to the no_prediction folder if no class 1 detections were found
            shutil.copy(img_path, no_prediction_dir)
    
    except Exception as e:
        print(f"Failed to process {img_path}: {str(e)}")
        print(traceback.format_exc())

def main():
    input_dir = os.path.expanduser("/home/cma/Downloads/classification_refined_2.v1i.clip/train/nogoal")
    output_dir = os.path.expanduser("~/classifier_data/nogoal_crop_refined3")
    no_prediction_dir = os.path.expanduser("~/classifier_data/no_prediction")
    
    # Ensure output directories exist
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(no_prediction_dir, exist_ok=True)
    
    # Get all image files in the input directory
    image_files = glob.glob(os.path.join(input_dir, "*.jpg")) + glob.glob(os.path.join(input_dir, "*.png"))
    
    # Process images using ProcessPoolExecutor
    with Pool(processes=4) as pool:
        pool.starmap(process_image, [(img_path, output_dir, no_prediction_dir) for img_path in image_files])

if __name__ == "__main__":
    main()