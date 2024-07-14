import cv2
from ultralytics import YOLO
import os
from concurrent.futures import ThreadPoolExecutor
import glob

# Load the YOLOv8 model
model = YOLO("/home/cma/capture/best_P_800_2.pt")

def process_image(img_path, output_dir):
    # Load the image
    img = cv2.imread(img_path)
    height, width, _ = img.shape

    # Run YOLOv8 inference
    results = model.predict(img, stream=True, conf=0.6)

    # Iterate through the detected objects
    for idx, result in enumerate(results):
        boxes = result.boxes
        for box in boxes:
            x1 = int(box.xyxy[0][0])
            y1 = int(box.xyxy[0][1])
            x2 = int(box.xyxy[0][2])
            y2 = int(box.xyxy[0][3])
            h = y2 - y1
            w = x2 - x1
            x1 = max(0, int(x1 - (w*0.7)))
            y1 = max(0, int(y1 - (h*0.4)))
            x2 = min(width, int(x2 + (w*0.7)))
            y2 = min(height, int(y2 + (h*0.4)))

            # Crop the image within the modified bounding box
            cropped_img = img[y1:y2, x1:x2]

            # Generate a unique filename for the cropped image
            base_name = os.path.splitext(os.path.basename(img_path))[0]
            save_path = os.path.join(output_dir, f"{base_name}_cropped_{idx}.jpg")
            cv2.imwrite(save_path, cropped_img)

def main():
    input_dir = os.path.expanduser("~/classifier_data/nogoal")
    output_dir =os.path.expanduser("~/classifier_data/nogoal_crop")

    # Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)

    # Get all image files in the input directory
    image_files = glob.glob(os.path.join(input_dir, "*.jpg")) + glob.glob(os.path.join(input_dir, "*.png"))

    # Process images using ThreadPoolExecutor
    with ThreadPoolExecutor() as executor:
        futures = [executor.submit(process_image, img_path, output_dir) for img_path in image_files]

        # Wait for all tasks to complete
        for future in futures:
            future.result()

if __name__ == "__main__":
    main()