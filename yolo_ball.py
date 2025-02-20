import cv2
from ultralytics import YOLO
import os
from concurrent.futures import ThreadPoolExecutor
import glob
import torch
import gc

# Load the YOLOv8 model
model = YOLO("/home/cma/capture/last_24_p2s_4.pt")

def process_image(img_path, output_dir):
    try:
        # Load the image
        print(f"Processing: {img_path}")
        img = cv2.imread(img_path)
        
        if img is None:
            print(f"Failed to load image: {img_path}")
            return

        # Run YOLOv8 inference with error handling
        with torch.no_grad():  # Reduce memory usage
            results = model.predict(img, stream=True)
            
            # Process the first (and only) result
            for result in results:
                boxes = result.boxes
                
                if len(boxes) > 0:
                    img_modified = img.copy()  # Create a copy for drawing
                    
                    for box in boxes:
                        cls = int(box.cls)
                        conf = float(box.conf)
                        
                        # Only process if class is 0 and confidence > 0.5
                        if cls == 0 and conf > 0.5:
                            # Get coordinates
                            x1, y1, x2, y2 = map(int, box.xyxy[0])
                            
                            # Draw the bounding box
                            cv2.rectangle(img_modified, (x1, y1), (x2, y2), (0, 255, 0), 2)
                            
                            # Add confidence score
                            cv2.putText(img_modified, 
                                      f'Class 0: {conf:.2f}',
                                      (x1, y1-10),
                                      cv2.FONT_HERSHEY_SIMPLEX,
                                      0.5, (0, 255, 0), 2)
                    
                    # Save the image with drawn boxes
                    base_name = os.path.basename(img_path)
                    save_path = os.path.join(output_dir, base_name)
                    cv2.imwrite(save_path, img_modified)
                
                # Clean up
                del boxes
                torch.cuda.empty_cache() if torch.cuda.is_available() else None
                gc.collect()
                
    except Exception as e:
        print(f"Error processing {img_path}: {str(e)}")
    finally:
        # Ensure cleanup
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
        gc.collect()

def main():
    # Set device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    
    # Set batch size to 1 to reduce memory usage
    model.overrides['batch'] = 1
    
    input_dir = os.path.expanduser("~/classifier_data/goal_crop_refined2")
    output_dir = os.path.expanduser("/home/cma/capture/post_problem/detections")
    
    # Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)
    
    # Get all image files
    image_files = glob.glob(os.path.join(input_dir, "*.jpg")) + \
                 glob.glob(os.path.join(input_dir, "*.png"))
    
    print(f"Found {len(image_files)} images to process")
    
    # Reduce number of workers to prevent memory issues
    num_workers = min(4, os.cpu_count() or 1)
    print(f"Using {num_workers} workers")
    
    # Process images using ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        futures = [executor.submit(process_image, img_path, output_dir)
                  for img_path in image_files]
        
        # Wait for all tasks to complete
        for future in futures:
            try:
                future.result()
            except Exception as e:
                print(f"Task failed with error: {str(e)}")
    
    print("Processing complete!")

if __name__ == "__main__":
    main()