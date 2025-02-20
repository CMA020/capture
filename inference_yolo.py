from ultralytics import YOLO
import os
from pathlib import Path
import cv2

def run_inference(weights_path, image_folder, output_folder, conf_threshold=0.25):
    """
    Run YOLOv8 inference on all images in a folder
    
    Args:
        weights_path (str): Path to the YOLOv8 weights file
        image_folder (str): Path to folder containing images
        output_folder (str): Path to save detection results
        conf_threshold (float): Confidence threshold for detections
    """
    # Create output folder if it doesn't exist
    os.makedirs(output_folder, exist_ok=True)
    
    # Load the model
    model = YOLO(weights_path)
    
    # Supported image extensions
    img_extensions = ('.jpg', '.jpeg', '.png', '.bmp')
    
    # Get all images in the folder
    images = [f for f in Path(image_folder).glob('*') if f.suffix.lower() in img_extensions]
    
    print(f"Found {len(images)} images in {image_folder}")
    
    # Process each image
    for img_path in images:
        print(f"Processing {img_path.name}")
        
        # Run inference
        results = model(img_path, conf=conf_threshold)
        
        # Get the first result (only one image at a time)
        result = results[0]
        
        # Read the original image
        img = cv2.imread(str(img_path))
        
        # Plot the results on the image
        plotted_img = result.plot()
        
        # Save the result
        output_path = os.path.join(output_folder, f"detected_{img_path.name}")
        cv2.imwrite(output_path, plotted_img)
        
        # Optionally, you can also save the detection results as text
        txt_path = os.path.join(output_folder, f"{img_path.stem}_detections.txt")
        with open(txt_path, 'w') as f:
            for box in result.boxes:
                class_id = int(box.cls)
                conf = float(box.conf)
                class_name = model.names[class_id]
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                f.write(f"{class_name} {conf:.2f} {x1:.1f} {y1:.1f} {x2:.1f} {y2:.1f}\n")

if __name__ == "__main__":
    # Configuration
    WEIGHTS_PATH = "/home/cma/capture/last_1920_FB_2_26.pt"
    IMAGE_FOLDER = "/home/cma/capture/post_problem"  # Replace with your image folder path
    OUTPUT_FOLDER = "/home/cma/capture/post_problem/detections"      # Replace with your desired output folder path
    CONF_THRESHOLD = 0.25                 # Adjust confidence threshold as needed
    
    # Run inference
    run_inference(WEIGHTS_PATH, IMAGE_FOLDER, OUTPUT_FOLDER, CONF_THRESHOLD)