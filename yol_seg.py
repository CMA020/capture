import cv2
import torch
from ultralytics import YOLO
import numpy as np

# Load the YOLOv8 segmentation model with your specific weights
model_path = "/home/cma/capture/last_24_p2s_4.pt"
model = YOLO(model_path)

def segment_and_draw(image_path, conf_threshold=0.25):
    """
    Perform segmentation on an image using the YOLOv8 model.
    
    Args:
        image_path: Path to the input image.
        conf_threshold: Confidence threshold for detections.
    
    Returns:
        Annotated image with segmentation masks and bounding boxes.
    """
    # Read the image
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not read image at {image_path}")
    
    # Convert BGR to RGB for inference
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Run inference
    results = model(img_rgb, conf=conf_threshold, verbose=False)
    
    # Create a copy for annotation
    annotated_img = img.copy()
    
    # Define colors for classes (BGR format)
    colors = {
        0: (0, 0, 255),  # Red for class 0
        1: (0, 0, 0)     # Black for class 1
    }
    
    # Process results (each result can contain boxes and masks)
    for r in results:
        boxes = r.boxes
        masks = r.masks  # segmentation masks
        
        # If segmentation masks are available, process them
        if masks is not None:
            # masks.xy holds list of polygons corresponding to each detection
            # Assuming that the order of masks.xy and boxes is aligned.
            for mask_pts, box in zip(masks.xy, boxes):
                # Get the class and confidence score
                cls = int(box.cls[0].item())
                conf = box.conf[0].item()
                
                # Convert mask polygon points to a NumPy array of integers
                mask_pts = np.array(mask_pts, dtype=np.int32)
                
                # Create an overlay and fill the segmentation polygon
                overlay = annotated_img.copy()
                color = colors.get(cls, (255, 255, 255))  # default white
                cv2.fillPoly(overlay, [mask_pts], color)
                cv2.addWeighted(overlay, 0.5, annotated_img, 0.5, 0, annotated_img)
                
                # Draw the bounding box
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                cv2.rectangle(annotated_img, (x1, y1), (x2, y2), color, 2)
                
                # Prepare label with class and confidence
                label = f"Class {cls}: {conf:.2f}"
                (label_width, label_height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                
                # Draw label background
                cv2.rectangle(annotated_img, (x1, y1 - label_height - 10), 
                              (x1 + label_width, y1), color, -1)
                
                # Draw label text
                text_color = (255, 255, 255) if cls == 1 else (0, 0, 0)
                cv2.putText(annotated_img, label, (x1, y1 - 5), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, text_color, 1)
        else:
            # If no masks exist, just draw bounding boxes as fallback
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                cls = int(box.cls[0].item())
                conf = box.conf[0].item()
                color = colors.get(cls, (255, 255, 255))
                cv2.rectangle(annotated_img, (x1, y1), (x2, y2), color, 2)
                label = f"Class {cls}: {conf:.2f}"
                (label_width, label_height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                cv2.rectangle(annotated_img, (x1, y1 - label_height - 10), 
                              (x1 + label_width, y1), color, -1)
                text_color = (255, 255, 255) if cls == 1 else (0, 0, 0)
                cv2.putText(annotated_img, label, (x1, y1 - 5), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, text_color, 1)
    
    return annotated_img

def process_video_segmentation(video_path, output_path=None, conf_threshold=0.25):
    """
    Process a video file with segmentation and draw segmentation masks and bounding boxes.
    
    Args:
        video_path: Path to input video.
        output_path: Path to save output video (optional).
        conf_threshold: Confidence threshold for detections.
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
    
    # Initialize VideoWriter if output path is provided
    if output_path:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    # Define colors (BGR format)
    colors = {
        0: (0, 0, 255),  # Red for class 0
        1: (0, 0, 0)     # Black for class 1
    }
    
    frame_count = 0
    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            print(f"Processing frame {frame_count}/{total_frames}")
            
            # Convert frame to RGB for inference
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = model(frame_rgb, conf=conf_threshold, verbose=False)
            
            # Process each result
            for r in results:
                boxes = r.boxes
                masks = r.masks
                if masks is not None:
                    for mask_pts, box in zip(masks.xy, boxes):
                        cls = int(box.cls[0].item())
                        conf = box.conf[0].item()
                        
                        mask_pts = np.array(mask_pts, dtype=np.int32)
                        overlay = frame.copy()
                        color = colors.get(cls, (255, 255, 255))
                        cv2.fillPoly(overlay, [mask_pts], color)
                        cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)
                        
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                        label = f"Class {cls}: {conf:.2f}"
                        (label_width, label_height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                        cv2.rectangle(frame, (x1, y1 - label_height - 10), 
                                      (x1 + label_width, y1), color, -1)
                        text_color = (255, 255, 255) if cls == 1 else (0, 0, 0)
                        cv2.putText(frame, label, (x1, y1 - 5), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, text_color, 1)
                else:
                    for box in boxes:
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                        cls = int(box.cls[0].item())
                        conf = box.conf[0].item()
                        color = colors.get(cls, (255, 255, 255))
                        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                        label = f"Class {cls}: {conf:.2f}"
                        (label_width, label_height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                        cv2.rectangle(frame, (x1, y1 - label_height - 10), 
                                      (x1 + label_width, y1), color, -1)
                        text_color = (255, 255, 255) if cls == 1 else (0, 0, 0)
                        cv2.putText(frame, label, (x1, y1 - 5), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, text_color, 1)
            
            # Display the processed frame
            cv2.imshow("Video Segmentation", frame)
            if output_path:
                out.write(frame)
            
            # Exit if 'q' is pressed
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    finally:
        cap.release()
        if output_path:
            out.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    # ---------- Process an Image ----------
    input_image_path = "/home/cma/capture/4.png"  # Update your image path
    segmented_image = segment_and_draw(input_image_path, conf_threshold=0.25)
    
    # Display the segmentation result
    cv2.imshow("Segmentation Result", segmented_image)
    #cv2.waitKey(0)
    cv2.destroyAllWindows()
    
    # Save the segmentation result
    output_image_path = "/home/cma/capture/segmentation_result.jpg"
    cv2.imwrite(output_image_path, segmented_image)
    print(f"Segmentation result saved to {output_image_path}")
    
    # ---------- Process a Video ----------
    # Uncomment and update the paths below if you wish to process a video file.
    # video_input_path = "/path/to/your/video.mp4"
    # video_output_path = "/path/to/save/output_video.mp4"
    # process_video_segmentation(video_input_path, output_path=video_output_path, conf_threshold=0.25)
