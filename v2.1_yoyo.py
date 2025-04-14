import torch
import cv2
import os
import json
from ultralytics import YOLO
import time
from collections import deque
import sys
from pathlib import Path
import numpy as np # Needed for distance calculation

# --- Configuration ---
MODEL_PATH = os.path.expanduser("/home/cma/Downloads/best_1_p2m.pt")
VIDEO_PATH = "/home/cma/Downloads/real10.mp4"
OUTPUT_DIR_IMAGES = "/home/cma/capture/tes_prds" # Directory for saved goal images
OUTPUT_DIR_VIDEOS = os.path.expanduser("/home/cma/capture/real10_tracked") # Directory for saved video clips
FRAME_PROCESSING_INTERVAL = 3 # Process every Nth frame
FRAME_WINDOW_SIZE = 4 # Number of frames to keep for tracking
PREDICTION_WINDOW_SIZE = 15 # Number of past goal predictions to consider
GOAL_CONFIRMATION_THRESHOLD = 7 # Min number of 'goal' predictions in window to save image/trigger video
VIDEO_SAVE_FRAMES_AFTER_TRIGGER = 45 # Number of frames to save after goal confirmed
BALL_MAX_WIDTH = 50 # Max width for an object to be considered a potential ball (class 0)
MOVEMENT_THRESHOLD_PIXELS = 5 # Min distance moved between frames to be considered 'real' movement

# --- Setup ---
os.makedirs(OUTPUT_DIR_IMAGES, exist_ok=True)
os.makedirs(OUTPUT_DIR_VIDEOS, exist_ok=True)

# YOLO model setup
try:
    model = YOLO(MODEL_PATH)
    print("YOLO model loaded successfully.")
except Exception as e:
    print(f"Error loading YOLO model: {e}")
    sys.exit(1)

# Video capture setup
vid = cv2.VideoCapture(VIDEO_PATH)
if not vid.isOpened():
    print(f"Error opening video file: {VIDEO_PATH}")
    sys.exit(1)

# Get video properties
frame_width = int(vid.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(vid.get(cv2.CAP_PROP_FRAME_HEIGHT))
# Ensure frame size is positive, default if read fails
if frame_width <= 0 or frame_height <= 0:
    print("Warning: Could not read frame dimensions, using default 640x480.")
    frame_width, frame_height = 640, 480 # Fallback size

# --- Data Structures ---
class Frame:
    """Represents a single frame and its detected objects."""
    def __init__(self, frame_number, image, goal_bbox=None, balls_list=None):
        self.frame_number = frame_number
        self.image = image  # The raw frame image
        self.goal = goal_bbox if goal_bbox is not None else None # Most confident class 1 bbox (x, y, w, h) or None
        self.balls = balls_list if balls_list is not None else [] # List of potential class 0 balls (x, y, w, h)

    def get_ball_center(self, ball_index):
        """Returns the center (x, y) of a ball by its index."""
        if 0 <= ball_index < len(self.balls):
            x, y, w, h = self.balls[ball_index]
            return (x, y)
        return None

# Global variables & Deques
goal_image_counter = 0
video_clip_counter = 0
total_frame_counter = 0 # Counts frames read from video
processed_frame_counter = 0 # Counts frames actually processed by YOLO

# Stores the last N Frame objects for tracking
frame_window = deque(maxlen=FRAME_WINDOW_SIZE)
# Stores the history of goal detection (1 for goal, 0 for no goal) based on tracking
prediction_window = deque(maxlen=PREDICTION_WINDOW_SIZE)
# Stores frames (raw or annotated) for saving video clips
video_save_stack = deque(maxlen=int(FRAME_WINDOW_SIZE * FRAME_PROCESSING_INTERVAL + VIDEO_SAVE_FRAMES_AFTER_TRIGGER * 1.5)) # Buffer size estimation

# Video saving setup
fourcc = cv2.VideoWriter_fourcc(*"XVID") # Or use "mp4v" for .mp4

# --- Helper Functions ---
def calculate_distance(point1, point2):
    """Calculates Euclidean distance between two points (x, y)."""
    if point1 is None or point2 is None:
        return float('inf') # Return infinity if one point is missing
    return np.sqrt((point1[0] - point2[0])**2 + (point1[1] - point2[1])**2)

def is_point_inside_bbox(point, bbox):
    """Checks if a point (x, y) is inside a bounding box (x, y, w, h)."""
    if point is None or bbox is None:
        return False
    x, y, w, h = bbox
    x_min, y_min = x - w // 2, y - h // 2
    x_max, y_max = x + w // 2, y + h // 2
    return (x_min <= point[0] <= x_max and
            y_min <= point[1] <= y_max)

def detect_objects(img):
    """Runs YOLO detection and extracts goal and potential balls."""
    results = model(img, imgsz=(1920, 1080), conf=0.3, verbose=False) # Adjust conf as needed, added verbose=False

    best_goal_bbox = None
    goal_confidence = -1.0
    potential_balls = []

    for result in results:
        boxes = result.boxes
        for box in boxes:
            cls = int(box.cls)
            x, y, w, h = map(int, box.xywh[0])
            conf = float(box.conf)

            # Check for Goal (Class 1) - keep the most confident one
            if cls == 1:
                if conf > goal_confidence:
                    goal_confidence = conf
                    best_goal_bbox = (x, y, w, h)

            # Check for Potential Balls (Class 0, width constraint)
            elif cls == 0 and w < BALL_MAX_WIDTH:
                potential_balls.append((x, y, w, h))
                # print(f"  Detected potential ball: w={w}, h={h}") # Optional debug print

    # Sort potential balls by x-coordinate to have a somewhat consistent order
    potential_balls.sort(key=lambda b: b[0])

    return best_goal_bbox, potential_balls

def annotate_frame(frame_obj, real_ball_indices=None):
    """Draws bounding boxes on the frame image."""
    annotated_img = frame_obj.image.copy()
    real_ball_indices = real_ball_indices if real_ball_indices is not None else set()

    # Annotate Goal (Class 1) in Red
    if frame_obj.goal:
        x, y, w, h = frame_obj.goal
        x_min, y_min = x - w // 2, y - h // 2
        x_max, y_max = x + w // 2, y + h // 2
        cv2.rectangle(annotated_img, (x_min, y_min), (x_max, y_max), (0, 0, 255), 2)
        cv2.putText(annotated_img, 'Goal', (x_min, y_min - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    # Annotate Balls (Class 0)
    for i, (x, y, w, h) in enumerate(frame_obj.balls):
        x_min, y_min = x - w // 2, y - h // 2
        x_max, y_max = x + w // 2, y + h // 2
        color = (0, 255, 0) if i in real_ball_indices else (255, 0, 0) # Green if real, Blue if potential
        label = f'Ball {i}' + (' (Real)' if i in real_ball_indices else '')
        cv2.rectangle(annotated_img, (x_min, y_min), (x_max, y_max), color, 2)
        cv2.putText(annotated_img, label, (x_min, y_min - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    return annotated_img

def save_video_clip(frames_to_save, clip_number):
    """Saves a sequence of frames as a video clip."""
    if not frames_to_save:
        print("Warning: No frames provided to save_video_clip.")
        return
    # Use dimensions from the first frame
    h, w, _ = frames_to_save[0].shape
    if w <= 0 or h <= 0:
        print(f"Warning: Invalid frame dimensions for video saving ({w}x{h}). Skipping clip {clip_number}.")
        return

    output_filename = f"goal_clip_{clip_number}.mkv" # Changed extension to mkv
    output_path = os.path.join(OUTPUT_DIR_VIDEOS, output_filename)
    print(f"Saving video clip: {output_path} ({len(frames_to_save)} frames, {w}x{h})")

    # Ensure VideoWriter gets valid dimensions
    out = cv2.VideoWriter(output_path, fourcc, 10, (w, h)) # Using 10 FPS for saved clips

    if not out.isOpened():
        print(f"Error: Could not open VideoWriter for {output_path}")
        return

    for frame_img in frames_to_save:
        # Ensure the frame being written has the correct dimensions
        if frame_img.shape[1] != w or frame_img.shape[0] != h:
            print(f"Warning: Frame dimension mismatch ({frame_img.shape[1]}x{frame_img.shape[0]} vs {w}x{h}). Resizing.")
            frame_img_resized = cv2.resize(frame_img, (w, h))
            out.write(frame_img_resized)
        else:
            out.write(frame_img)

    out.release()
    print(f"Video clip {clip_number} saved.")

# --- Main Loop ---
if __name__ == '__main__':
    save_video_pending = False
    frames_recorded_after_trigger = 0
    start_time = time.time()

    try:
        while True:
            ret, img = vid.read()
            if not ret:
                print("End of video stream.")
                break

            total_frame_counter += 1
            current_timestamp = total_frame_counter / vid.get(cv2.CAP_PROP_FPS) if vid.get(cv2.CAP_PROP_FPS) > 0 else total_frame_counter / 30.0 # Estimate timestamp

            # Add the *original* frame to the video save stack first
            video_save_stack.append(img.copy())

            # --- Process frame at intervals ---
            if total_frame_counter % FRAME_PROCESSING_INTERVAL == 0:
                processed_frame_counter += 1
                print(f"\n--- Processing Frame {total_frame_counter} (Processed: {processed_frame_counter}) ---")

                # 1. Detect objects in the current frame
                goal_bbox, potential_balls = detect_objects(img)

                # 2. Create Frame object
                current_frame_obj = Frame(total_frame_counter, img, goal_bbox, potential_balls)
                frame_window.append(current_frame_obj)
                print(f"Frame {total_frame_counter}: Goal={current_frame_obj.goal is not None}, Balls={len(current_frame_obj.balls)}")


                # 3. Tracking and Goal Check (only if window is full)
                goal_detected_in_frame = False
                real_ball_indices_in_frame = set()

                if len(frame_window) == FRAME_WINDOW_SIZE:
                    # Get the frames from the window
                    f_new = frame_window[-1]
                    f_prev1 = frame_window[-2]
                    # f_prev2 = frame_window[-3] # Can be used for more robust tracking later
                    # f_prev3 = frame_window[-4] # Can be used for more robust tracking later

                    print(f"Tracking check: Comparing Frame {f_new.frame_number} ({len(f_new.balls)} balls) with Frame {f_prev1.frame_number} ({len(f_prev1.balls)} balls)")

                    # Iterate through balls in the newest frame
                    for i, ball_new_bbox in enumerate(f_new.balls):
                        ball_new_center = f_new.get_ball_center(i)

                        # Check for corresponding ball in the previous frame (simple index matching)
                        if i < len(f_prev1.balls):
                            ball_prev1_center = f_prev1.get_ball_center(i)

                            # Calculate movement distance
                            distance = calculate_distance(ball_new_center, ball_prev1_center)
                            # print(f"  Ball {i}: Center New={ball_new_center}, Center Prev={ball_prev1_center}, Dist={distance:.2f}")

                            # Check if movement threshold is met
                            if distance > MOVEMENT_THRESHOLD_PIXELS:
                                print(f"  Ball {i}: Movement detected (Dist: {distance:.2f} > {MOVEMENT_THRESHOLD_PIXELS})")
                                real_ball_indices_in_frame.add(i) # Mark as potentially 'real'

                                # Check if this 'real' ball is inside the goal of the *current* frame
                                if is_point_inside_bbox(ball_new_center, f_new.goal):
                                    print(f"  !!! Goal Condition Met: Real Ball {i} is inside Goal Bbox in Frame {f_new.frame_number} !!!")
                                    goal_detected_in_frame = True
                                    # Optional: break inner loop if one goal is enough per frame
                                    # break
                        else:
                            print(f"  Ball {i}: No corresponding ball found in previous frame (Index {i} out of bounds for {len(f_prev1.balls)} balls).")
                    # End of ball loop for the current frame

                # 4. Update Prediction Window
                prediction_window.append(1 if goal_detected_in_frame else 0)
                print(f"Prediction Window: {list(prediction_window)}, Sum={sum(prediction_window)}")

                # 5. Annotate the processed frame (including 'real' ball status)
                annotated_img = annotate_frame(current_frame_obj, real_ball_indices_in_frame)

                # Update the frame in the video_save_stack with the annotated version
                # Find the corresponding original frame and replace it
                for i in range(len(video_save_stack)):
                    # This assumes frame numbers are reliable, might need a safer check
                    # A simple approach: replace the last added frame if it was the one just processed
                    if i == len(video_save_stack) - 1 : # If it's the most recent frame
                         video_save_stack[-1] = annotated_img
                         break # Found and replaced


                # 6. Check Goal Confirmation & Save Image
                if sum(prediction_window) >= GOAL_CONFIRMATION_THRESHOLD:
                    if not save_video_pending: # Trigger only once per confirmation event
                         goal_image_counter += 1
                         output_filename = f"goal_confirmed_{goal_image_counter}_frame_{current_frame_obj.frame_number}.jpg"
                         output_path = os.path.join(OUTPUT_DIR_IMAGES, output_filename)
                         cv2.imwrite(output_path, annotated_img)
                         print(f"*** Goal Confirmed! Saving image: {output_path} ***")

                         # Trigger video saving sequence
                         save_video_pending = True
                         frames_recorded_after_trigger = 0 # Reset counter for this new trigger

                # --- Display ---
                # Resize for display if needed
                display_img = cv2.resize(annotated_img, (1280, 720)) # Adjust display size
                cv2.imshow("Processed Frame", display_img)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                     print("Exit requested.")
                     break

            # --- Video Saving Logic ---
            if save_video_pending:
                frames_recorded_after_trigger += 1
                # Check if enough frames are recorded *after* the trigger
                if frames_recorded_after_trigger >= VIDEO_SAVE_FRAMES_AFTER_TRIGGER:
                    video_clip_counter += 1
                    # Collect frames from the buffer for the clip
                    frames_to_save_list = list(video_save_stack)
                    save_video_clip(frames_to_save_list, video_clip_counter)
                    save_video_pending = False # Reset trigger
                    frames_recorded_after_trigger = 0 # Reset counter
                    # Optional: Clear buffer after saving? Depends if overlap is desired
                    # video_save_stack.clear()


    except Exception as e:
        print(f"\n--- An error occurred during processing ---")
        import traceback
        print(f"Error Type: {type(e).__name__}")
        print(f"Error Message: {e}")
        print("Traceback:")
        traceback.print_exc()
        print("--------------------------------------------")

    finally:
        # --- Cleanup ---
        end_time = time.time()
        total_time = end_time - start_time
        avg_fps_overall = total_frame_counter / total_time if total_time > 0 else 0
        avg_fps_processed = processed_frame_counter / total_time if total_time > 0 else 0

        print("\n--- Processing Summary ---")
        print(f"Total time elapsed: {total_time:.2f} seconds")
        print(f"Total frames read: {total_frame_counter}")
        print(f"Total frames processed by YOLO: {processed_frame_counter}")
        print(f"Average FPS (Overall): {avg_fps_overall:.2f}")
        print(f"Average FPS (Processed Frames): {avg_fps_processed:.2f}")
        print(f"Goal images saved: {goal_image_counter}")
        print(f"Video clips saved: {video_clip_counter}")

        vid.release()
        cv2.destroyAllWindows()
        print("Resources released.")