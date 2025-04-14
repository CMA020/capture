import torch
import cv2
import os
import json
from ultralytics import YOLO
import time
from collections import deque
import sys
from pathlib import Path

# YOLO model setup
model = YOLO(os.path.expanduser("/home/cma/Downloads/best_1_p2m.pt"))

# Global variables
vid = cv2.VideoCapture("/home/cma/Downloads/real10.mp4")
goal_counter = 0
frame_counter = 0
rows, cols = 0, 0
class1_coords = None

# Frame stack for video saving
frame_stack = deque(maxlen=300)

# Prediction window for tracking last 10 predictions
prediction_window = deque(maxlen=15)

# Video saving setup
fourcc = cv2.VideoWriter_fourcc(*"XVID")
output_directory = os.path.expanduser("/home/cma/capture/real10")
os.makedirs(output_directory, exist_ok=True)
video_counter = 0

def is_point_inside_bbox(point, bbox):
    """
    Check if a point is inside a bounding box.
    
    :param point: (x, y) coordinates of the point
    :param bbox: (x, y, w, h) of the bounding box
    :return: Boolean indicating if point is inside bbox
    """
    x, y, w, h = bbox
    x_min, y_min = x - w//2, y - h//2
    x_max, y_max = x + w//2, y + h//2
    
    return (x_min <= point[0] <= x_max and 
            y_min <= point[1] <= y_max)

def predict(img):
    global class1_coords, goal_counter
    results = model(img, imgsz=(1920, 1080), show=False)
    
    # Reset class1_coords for this frame
    class1_coords = None
    small_objects = []
    
    # Create a copy of the image for annotation
    annotated_img = img.copy()
    
    for result in results:
        boxes = result.boxes
        for box in boxes:
            cls = int(box.cls)
            x, y, w, h = map(int, box.xywh[0])
            x_min, y_min = x - w//2, y - h//2
            x_max, y_max = x + w//2, y + h//2
            
            # Annotate class 1 in red
            if cls == 1:
                class1_coords = (x, y, w, h)
                cv2.rectangle(annotated_img, (x_min, y_min), (x_max, y_max), (0, 0, 255), 2)
                cv2.putText(annotated_img, 'Class 1', (x_min, y_min-10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
            
            # Annotate class 0 in blue if width < 50
            if cls == 0 and w < 50:
                small_objects.append((x, y, w, h))
                print(w , "width " , h , "height ")

                cv2.rectangle(annotated_img, (x_min, y_min), (x_max, y_max), (255, 0, 0), 2)
                cv2.putText(annotated_img, 'Class 0', (x_min, y_min-10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2)
    
    # Check if any small objects are inside the class 1 bbox
    goal_in_this_frame = False
    if class1_coords:
        for obj in small_objects:
            # Get center of small object
            obj_center = (obj[0], obj[1])
            
            # Check if object center is inside class 1 bbox
            if is_point_inside_bbox(obj_center, class1_coords):
                goal_in_this_frame = True
                break
    
    # Update prediction window
    prediction_window.append(1 if goal_in_this_frame else 0)
    
    # Check goal condition
    goal_count = sum(prediction_window)
    
    # Save image if goal condition met
    if goal_count >= 7:
        goal_counter += 1
        output_directory = "/home/cma/capture/tes_prds"
        os.makedirs(output_directory, exist_ok=True)
        output_filename = f"goal_{goal_counter}.jpg"
        output_path = os.path.join(output_directory, output_filename)
        cv2.imwrite(output_path, annotated_img)
        
        return 0, annotated_img  # Goal detected, return annotated frame
    
    return 1, annotated_img  # No goal, return annotated frame

def save_video(frames, counter):
    global rows, cols
    output_filename = f"{counter}.mkv"
    output_path = os.path.join(output_directory, output_filename)
    out = cv2.VideoWriter(output_path, fourcc, 30, (cols, rows))
    for frame in frames:
        out.write(frame)
    out.release()

if __name__ == '__main__':
    save_pending = False
    start_time = time.time()
    frame_count = 0
    frames_after_prediction = 0
    
    try:
        while True:
            ret, img = vid.read()
            if not ret:
                break
            
            frame_count += 1
            rows, cols, _ = img.shape
            frame_counter += 1
            
            if frame_counter % 3 == 0:  # Process every 3rd frame
                prediction, annotated_frame = predict(img)
                frame_stack.append(annotated_frame)  # Add annotated frame to stack
                # Set save_pending to True ONLY when prediction is 0 (goal detected)
                if prediction == 0:
                    save_pending = True
                    frames_after_prediction = 0
            else:
                frame_stack.append(img)  # Add original frame when not processing
            
            # If save_pending is True, increment frames_after_prediction
            if save_pending:
                frames_after_prediction += 1
                # After 45 frames, save the video and reset save_pending
                if frames_after_prediction >= 45:
                    video_counter += 1
                    save_video(frame_stack, video_counter)
                    save_pending = False
                    frames_after_prediction = 0
    
    except Exception as e:
        print(f"An error occurred: {e}")
    finally:
        end_time = time.time()
        total_time = end_time - start_time
        fps = frame_count / total_time
        print(f"Total processing time: {total_time:.2f} seconds")
        print(f"Total frames processed: {frame_count}")
        print(f"Average FPS: {fps:.2f}")
        vid.release()
        cv2.destroyAllWindows()