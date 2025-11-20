from ultralytics import YOLO
import os
import cv2
import numpy as np
import time

# Initialize YOLO model (custom model, assumed compatible with Ultralytics)
model = YOLO(os.path.expanduser('/home/cma/capture/yolov8m-football.pt'))
# Optional: Use YOLOv11 model instead
# model = YOLO('yolo11n.pt')  # Download from Ultralytics or specify path

# Initialize video capture
cap = cv2.VideoCapture(os.path.expanduser('/home/cma/Downloads/real10.mp4'))
# Check if video opened successfully
if not cap.isOpened():
    print("Error: Could not open video file.")
    exit()

def predict(img):
    """
    Run YOLO prediction on an image and return bounding box results.
    """
    # Run prediction with show=False to avoid Ultralytics' internal GUI calls
    results = model.predict(img, save=False, show=False)
    
    # Process bounding boxes
    detections = []
    for result in results:
        boxes = result.boxes  # Bounding box outputs
        for box in boxes:
            if int(box.cls) == 0:  # Assuming class 0 is of interest (e.g., football)
                x, y, w, h = map(int, box.xywh[0])  # Extract xywh coordinates
                class_id = int(box.cls)
                confidence = float(box.conf)
                detections.append({
                    'class_id': class_id,
                    'x': x,
                    'y': y,
                    'w': w,
                    'h': h,
                    'confidence': confidence
                })
                print(f"Detected: class={class_id}, x={x}, y={y}, w={w}, h={h}, conf={confidence:.2f}")
    
    return detections

def camera1():
    frame_counter = 0
    start_time = time.time()
    
    # Create a window for display
    cv2.namedWindow('YOLO Detections', cv2.WINDOW_NORMAL)
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("End of video or error reading frame.")
            break
            
        print("Processing frame", frame_counter)
        frame_counter += 1
        
        # Process every third frame
        if frame_counter % 3 == 0:
            # Run prediction and get detections
            detections = predict(frame)
            
            # Draw bounding boxes on frame
            for det in detections:
                x, y, w, h = det['x'], det['y'], det['w'], det['h']
                # Draw rectangle (top-left and bottom-right coordinates)
                x1, y1 = x - w // 2, y - h // 2
                x2, y2 = x + w // 2, y + h // 2
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, f"Class {det['class_id']} ({det['confidence']:.2f})",
                           (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            
            # Display the frame with bounding boxes
            cv2.imshow('YOLO Detections', frame)
            
            # Check for 'q' key to exit
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("User interrupted.")
                break
        
        # Optional: Break after a certain time (e.g., 30 seconds)
        if time.time() - start_time > 30:
            print("Stopping after 30 seconds.")
            break
    
    # Release resources
    cap.release()
    cv2.destroyAllWindows()
    print("Video capture released and windows closed.")

if __name__ == '__main__':
    camera1()