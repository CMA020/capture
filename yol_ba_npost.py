import cv2
import torch
from ultralytics import YOLO
import numpy as np
from PIL import Image

# Load the YOLOv8 model with your specific weights
model_path = "/home/cma/capture/last_24_p2s_4.pt"
model = YOLO(model_path)

def detect_and_draw(image_path, conf_threshold=0.25):
    """
    Detect objects in an image and draw bounding boxes with
    red for class 0 and black for class 1
    
    Args:
        image_path: Path to the input image
        conf_threshold: Confidence threshold for detections
    
    Returns:
        Image with bounding boxes drawn
    """
    # Read the image
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not read image at {image_path}")
    
    # Convert BGR to RGB (YOLOv8 expects RGB)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Run inference
    results = model(img_rgb, conf=conf_threshold, verbose=False)
    
    # Create a copy for drawing
    annotated_img = img.copy()
    
    # Define colors for different classes (BGR format for OpenCV)
    colors = {
        0: (0, 0, 255),  # Red for class 0 (BGR format)
        1: (0, 0, 0)     # Black for class 1 (BGR format)
    }
    
    # Process the results
    for r in results:
        boxes = r.boxes
        
        for box in boxes:
            # Get box coordinates
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
            
            # Get class and confidence
            cls = int(box.cls[0].item())
            conf = box.conf[0].item()
            
            # Draw bounding box with color based on class
            color = colors.get(cls, (255, 255, 255))  # Default to white if class not in colors dict
            cv2.rectangle(annotated_img, (x1, y1), (x2, y2), color, 2)
            
            # Add label with class and confidence
            label = f"Class {cls}: {conf:.2f}"
            (label_width, label_height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            
            # Draw label background
            cv2.rectangle(annotated_img, (x1, y1 - label_height - 10), (x1 + label_width, y1), color, -1)
            
            # Draw label text
            text_color = (255, 255, 255) if cls == 1 else (0, 0, 0)  # White text for black box, black text for red box
            cv2.putText(annotated_img, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, text_color, 1)
    
    return annotated_img
def process_video(video_path, output_path=None, conf_threshold=0.25):
    """
    Process a video file and draw bounding boxes
    
    Args:
        video_path: Path to input video
        output_path: Path to save output video (optional)
        conf_threshold: Confidence threshold for detections
    """
    # Open the video file
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video at {video_path}")
    
    # Get video properties
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Create VideoWriter if output path is specified
    if output_path:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # or 'XVID'
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    frame_count = 0
    
    # Define colors (BGR format for OpenCV)
    colors = {
        0: (0, 0, 255),  # Red for class 0
        1: (0, 0, 0)     # Black for class 1
    }
    
    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            print(f"Processing frame {frame_count}/{total_frames}")
            
            # Convert BGR to RGB for YOLOv8
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Run inference
            results = model(frame_rgb, conf=conf_threshold, verbose=False)
            
            # Process the results
            for r in results:
                boxes = r.boxes
                
                for box in boxes:
                    # Get box coordinates
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                    
                    # Get class and confidence
                    cls = int(box.cls[0].item())
                    conf = box.conf[0].item()
                    
                    # Draw bounding box with color based on class
                    color = colors.get(cls, (255, 255, 255))  # Default to white
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    
                    # Add label with class and confidence
                    label = f"Class {cls}: {conf:.2f}"
                    (label_width, label_height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                    
                    # Draw label background
                    cv2.rectangle(frame, (x1, y1 - label_height - 10), (x1 + label_width, y1), color, -1)
                    
                    # Draw label text
                    text_color = (255, 255, 255) if cls == 1 else (0, 0, 0)
                    cv2.putText(frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, text_color, 1)
            
            # Display the result
            cv2.imshow("Detection", frame)
            
            # Write frame to output video if specified
            if output_path:
                out.write(frame)
            
            # Break if 'q' is pressed
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
    finally:
        # Release resources
        cap.release()
        if output_path:
            out.release()
        cv2.destroyAllWindows()

# Uncomment to process a video
# process_video("path/to/your/video.mp4", "output_video.mp4")
# Example usage
if __name__ == "__main__":
    # Replace with your input image path
    #input_image_path = "/home/cma/capture/goal_data_vccropeed/Screenshot-57-_png_jpg.rf.e0828426bebaa097f424e55dd333d46a_cropped_0.jpg"
    process_video("/home/cma/capture/manc.mp4")
    # Detect and draw bounding boxes
    result_image = detect_and_draw(input_image_path)
    
    # Display the result
    # cv2.imshow("Detection Result", result_image)
    # cv2.waitKey(1)
    # cv2.destroyAllWindows()
    
    # # Save the result
    # output_path = "/home/cma/capture/detection_result.jpg"
    # cv2.imwrite(output_path, result_image)
    print(f"Result saved to {output_path}")

# For processing video
