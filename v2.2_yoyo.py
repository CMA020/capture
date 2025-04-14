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
import traceback # For detailed error printing

# --- Configuration ---
MODEL_PATH = os.path.expanduser("/home/cma/Downloads/best_1_p2m.pt")
VIDEO_PATH = "/home/cma/Downloads/real10.mp4"
OUTPUT_DIR_IMAGES = "/home/cma/capture/tes_prds" # Directory for saved goal images
OUTPUT_DIR_VIDEOS = os.path.expanduser("/home/cma/capture/real10_tracked2") # Directory for saved video clips
FRAME_PROCESSING_INTERVAL = 3 # Process every Nth frame
FRAME_WINDOW_SIZE = 4 # Number of frames to keep for tracking
PREDICTION_WINDOW_SIZE = 5 # Number of past goal predictions to consider
GOAL_CONFIRMATION_THRESHOLD = 3 # Min number of 'goal' predictions in window to save image/trigger video
VIDEO_SAVE_FRAMES_AFTER_TRIGGER = 45 # Number of frames to save after goal confirmed
BALL_MAX_WIDTH = 50 # Max width for an object to be considered a potential ball (class 0)
MOVEMENT_THRESHOLD_PIXELS = 20 # Min distance moved BETWEEN EACH consecutive frame pair across the window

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
fps_video = vid.get(cv2.CAP_PROP_FPS)
# Ensure frame size is positive, default if read fails
if frame_width <= 0 or frame_height <= 0:
    print("Warning: Could not read frame dimensions, using default 1920x1080.")
    frame_width, frame_height = 1920, 1080 # Fallback size
if fps_video <= 0:
    print("Warning: Could not read video FPS, using default 30.")
    fps_video = 30.0 # Fallback FPS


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
            # Ensure balls list contains tuples/lists of at least 2 elements (x,y)
            if isinstance(self.balls[ball_index], (list, tuple)) and len(self.balls[ball_index]) >= 2:
                x, y = self.balls[ball_index][:2] # Take first two elements as x, y
                return (int(x), int(y))
            else:
                # Handle cases where ball format might be unexpected (e.g., just coords)
                # This part might need adjustment based on exact format stored in self.balls
                print(f"Warning: Unexpected format for ball at index {ball_index} in frame {self.frame_number}. Ball data: {self.balls[ball_index]}")
                return None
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
# Estimate buffer size: Processed frames interval buffer + frames after trigger + some margin
buffer_size = int((FRAME_WINDOW_SIZE * FRAME_PROCESSING_INTERVAL) + VIDEO_SAVE_FRAMES_AFTER_TRIGGER * 1.5)
video_save_stack = deque(maxlen=buffer_size)

# Video saving setup
fourcc = cv2.VideoWriter_fourcc(*"XVID") # Or use "mp4v" for .mp4

# --- Helper Functions ---
def calculate_distance(point1, point2):
    """Calculates Euclidean distance between two points (x, y)."""
    if point1 is None or point2 is None:
        return float('inf') # Return infinity if one point is missing
    # Ensure points are numeric tuples/lists
    try:
        return np.sqrt((float(point1[0]) - float(point2[0]))**2 + (float(point1[1]) - float(point2[1]))**2)
    except (TypeError, IndexError) as e:
        print(f"Error calculating distance between {point1} and {point2}: {e}")
        return float('inf')


def is_point_inside_bbox(point, bbox):
    """Checks if a point (x, y) is inside a bounding box (x, y, w, h)."""
    if point is None or bbox is None:
        return False
    # Ensure bbox has 4 elements and point has 2
    if not (isinstance(bbox, (list, tuple)) and len(bbox) == 4 and
            isinstance(point, (list, tuple)) and len(point) == 2):
        # print(f"Warning: Invalid input for is_point_inside_bbox. Point: {point}, Bbox: {bbox}")
        return False

    try:
        x, y, w, h = map(int, bbox)
        px, py = map(int, point)
        x_min, y_min = x - w // 2, y - h // 2
        x_max, y_max = x + w // 2, y + h // 2
        return (x_min <= px <= x_max and y_min <= py <= y_max)
    except (ValueError, TypeError) as e:
        print(f"Error in is_point_inside_bbox calculation with point {point} and bbox {bbox}: {e}")
        return False


def detect_objects(img):
    """Runs YOLO detection and extracts goal and potential balls."""
    # Ensure image is valid
    if img is None or img.size == 0:
        print("Error: Invalid image passed to detect_objects.")
        return None, []

    try:
        results = model(img, imgsz=(frame_width, frame_height), conf=0.3, verbose=False) # Use read frame dimensions
    except Exception as e:
        print(f"Error during YOLO model inference: {e}")
        return None, []


    best_goal_bbox = None
    goal_confidence = -1.0
    potential_balls = []

    # Check if results is iterable and contains expected structure
    if results is None:
         print("Warning: YOLO model returned None results.")
         return None, []

    try:
        for result in results:
             # Check if result has 'boxes' attribute
            if not hasattr(result, 'boxes') or result.boxes is None:
                # print("Warning: Result object missing 'boxes' attribute or it's None.")
                continue # Skip this result if boxes are missing

            boxes = result.boxes
            for box in boxes:
                # Ensure box structure is as expected
                if box.cls is None or box.xywh is None or box.conf is None:
                     # print("Warning: Skipping box with missing attributes (cls, xywh, or conf).")
                     continue

                try:
                    cls = int(box.cls)
                    # Ensure xywh has the expected format (e.g., a tensor or list with one inner list/tensor)
                    if isinstance(box.xywh, torch.Tensor):
                        xywh_data = box.xywh[0].tolist() # Extract list from tensor
                    elif isinstance(box.xywh, (list, np.ndarray)) and len(box.xywh) > 0:
                        xywh_data = box.xywh[0] # Assume first element contains the coords
                    else:
                        print(f"Warning: Unexpected xywh format: {type(box.xywh)}, value: {box.xywh}. Skipping box.")
                        continue

                    if len(xywh_data) < 4:
                         print(f"Warning: xywh data has fewer than 4 elements: {xywh_data}. Skipping box.")
                         continue

                    x, y, w, h = map(int, xywh_data[:4])
                    conf = float(box.conf)

                    # Check for Goal (Class 1) - keep the most confident one
                    if cls == 1:
                        if conf > goal_confidence:
                            goal_confidence = conf
                            best_goal_bbox = (x, y, w, h)

                    # Check for Potential Balls (Class 0, width constraint)
                    elif cls == 0 and w < BALL_MAX_WIDTH and w > 0 and h > 0: # Added w>0, h>0 check
                        potential_balls.append((x, y, w, h))

                except (ValueError, TypeError, IndexError) as e:
                    print(f"Error processing box data (cls={box.cls}, xywh={box.xywh}, conf={box.conf}): {e}")
                    continue # Skip this problematic box

    except Exception as e:
         print(f"Error iterating through YOLO results: {e}")
         # Depending on the error, you might want to return or continue


    # Sort potential balls by x-coordinate to have a somewhat consistent order
    # Add error handling in case sorting fails (e.g., non-comparable elements)
    try:
        potential_balls.sort(key=lambda b: b[0] if isinstance(b, (list, tuple)) and len(b) > 0 else 0)
    except Exception as e:
        print(f"Error sorting potential balls: {e}. Proceeding with unsorted list.")


    return best_goal_bbox, potential_balls


def annotate_frame(frame_obj, real_ball_indices=None):
    """Draws bounding boxes on the frame image.
       - Goal in Red.
       - All potential balls initially drawn in Blue.
       - 'Real' balls are then re-drawn in Black on top.
    """
    # Ensure input frame object and image are valid
    if frame_obj is None or frame_obj.image is None:
        print("Error: Invalid frame object or image passed to annotate_frame.")
        # Return a placeholder or raise an error depending on desired handling
        # For now, returning a black image of default size
        # Ensure frame_height and frame_width are accessible here, e.g., declared globally or passed
        global frame_width, frame_height
        return np.zeros((frame_height, frame_width, 3), dtype=np.uint8)


    annotated_img = frame_obj.image.copy()
    real_ball_indices = real_ball_indices if real_ball_indices is not None else set()
    font = cv2.FONT_HERSHEY_SIMPLEX
    red_color = (0, 0, 255)
    blue_color = (255, 0, 0)
    black_color = (0, 0, 0)


    # --- Annotate Goal (Class 1) in Red ---
    if frame_obj.goal:
         # Ensure goal is a valid bbox tuple/list
        if isinstance(frame_obj.goal, (list, tuple)) and len(frame_obj.goal) == 4:
            try:
                x, y, w, h = map(int, frame_obj.goal)
                if w > 0 and h > 0: # Check for valid width/height
                    x_min, y_min = max(0, x - w // 2), max(0, y - h // 2) # Clamp coords to be >= 0
                    x_max, y_max = min(annotated_img.shape[1], x + w // 2), min(annotated_img.shape[0], y + h // 2) # Clamp to image bounds

                    cv2.rectangle(annotated_img, (x_min, y_min), (x_max, y_max), red_color, 2)
                    cv2.putText(annotated_img, 'Goal', (x_min, max(15, y_min - 10)), # Ensure text y-coord is within bounds
                                font, 0.7, red_color, 2)
            except (ValueError, TypeError) as e:
                 print(f"Error annotating goal {frame_obj.goal}: {e}")
        else:
             print(f"Warning: Invalid goal format for annotation: {frame_obj.goal}")


    # --- Annotate Balls (Class 0) ---

    # Pass 1: Draw ALL detected potential balls in BLUE
    if frame_obj.balls:
        for i, ball_bbox in enumerate(frame_obj.balls):
            if isinstance(ball_bbox, (list, tuple)) and len(ball_bbox) == 4:
                try:
                    x, y, w, h = map(int, ball_bbox)
                    if w > 0 and h > 0:
                        x_min, y_min = max(0, x - w // 2), max(0, y - h // 2)
                        x_max, y_max = min(annotated_img.shape[1], x + w // 2), min(annotated_img.shape[0], y + h // 2)
                        label = f'B{i}' # Basic label for this pass

                        cv2.rectangle(annotated_img, (x_min, y_min), (x_max, y_max), blue_color, 2)
                        cv2.putText(annotated_img, label, (x_min, max(15, y_min - 10)),
                                    font, 0.6, blue_color, 2)
                except (ValueError, TypeError) as e:
                        print(f"Error annotating ball (pass 1) {ball_bbox} at index {i}: {e}")
            else:
                print(f"Warning: Invalid ball format (pass 1) for annotation at index {i}: {ball_bbox}")

    # Pass 2: Re-draw only the REAL balls in BLACK (on top of any blue ones)
    if frame_obj.balls:
        for i, ball_bbox in enumerate(frame_obj.balls):
            if i in real_ball_indices: # Check if this ball was marked as real
                if isinstance(ball_bbox, (list, tuple)) and len(ball_bbox) == 4:
                    try:
                        x, y, w, h = map(int, ball_bbox)
                        if w > 0 and h > 0:
                            x_min, y_min = max(0, x - w // 2), max(0, y - h // 2)
                            x_max, y_max = min(annotated_img.shape[1], x + w // 2), min(annotated_img.shape[0], y + h // 2)
                            label = f'B{i}*' # Add '*' to label for real balls

                            # Draw rectangle and text in black
                            cv2.rectangle(annotated_img, (x_min, y_min), (x_max, y_max), black_color, 2)
                            cv2.putText(annotated_img, label, (x_min, max(15, y_min - 10)),
                                        font, 0.6, black_color, 2)
                    except (ValueError, TypeError) as e:
                            print(f"Error annotating real ball (pass 2) {ball_bbox} at index {i}: {e}")
                else:
                    print(f"Warning: Invalid real ball format (pass 2) for annotation at index {i}: {ball_bbox}")

    return annotated_img

def save_video_clip(frames_to_save, clip_number, target_fps, target_width, target_height):
    """Saves a sequence of frames as a video clip."""
    if not frames_to_save:
        print("Warning: No frames provided to save_video_clip.")
        return
    # Use target dimensions passed as arguments
    if target_width <= 0 or target_height <= 0:
        print(f"Warning: Invalid target dimensions for video saving ({target_width}x{target_height}). Skipping clip {clip_number}.")
        return

    output_filename = f"goal_clip_{clip_number}.mkv" # Changed extension to mkv
    output_path = os.path.join(OUTPUT_DIR_VIDEOS, output_filename)
    print(f"Saving video clip: {output_path} ({len(frames_to_save)} frames, {target_width}x{target_height}, {target_fps} FPS)")

    # Ensure VideoWriter gets valid dimensions and FPS
    out = cv2.VideoWriter(output_path, fourcc, target_fps, (target_width, target_height))

    if not out.isOpened():
        print(f"Error: Could not open VideoWriter for {output_path}")
        return

    for i, frame_img in enumerate(frames_to_save):
        if frame_img is None:
             print(f"Warning: Frame {i} in save buffer is None. Skipping frame.")
             continue
        # Ensure the frame being written has the correct dimensions
        try:
            if frame_img.shape[1] != target_width or frame_img.shape[0] != target_height:
                # print(f"Warning: Frame {i} dimension mismatch ({frame_img.shape[1]}x{frame_img.shape[0]} vs {target_width}x{target_height}). Resizing.")
                frame_img_resized = cv2.resize(frame_img, (target_width, target_height))
                out.write(frame_img_resized)
            else:
                out.write(frame_img)
        except Exception as e:
             print(f"Error writing frame {i} to video: {e}")
             # Decide whether to continue or break based on error severity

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

            # Ensure img is valid before proceeding
            if img is None or img.size == 0:
                 print("Warning: Read invalid frame from video. Skipping.")
                 continue

            total_frame_counter += 1
            current_timestamp = total_frame_counter / fps_video if fps_video > 0 else total_frame_counter / 30.0 # Use read FPS

            # Add the *original* frame to the video save stack first
            # Make sure to copy to avoid issues if img is modified later
            video_save_stack.append(img.copy())

            # --- Process frame at intervals ---
            annotated_img_for_display = img # Default to showing original if not processed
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

                # ==================================================================
                # STRICT 4-FRAME TRACKING LOGIC
                # ==================================================================
                if len(frame_window) == FRAME_WINDOW_SIZE:
                    # Get all 4 frames from the window
                    f_new = frame_window[-1]
                    f_prev1 = frame_window[-2]
                    f_prev2 = frame_window[-3]
                    f_prev3 = frame_window[-4]

                    print(f"Tracking check (Strict 4-frame): Comparing Frames {f_new.frame_number}, {f_prev1.frame_number}, {f_prev2.frame_number}, {f_prev3.frame_number}")

                    # Iterate through balls in the newest frame
                    for i, ball_new_bbox in enumerate(f_new.balls):
                        print(f"  Checking Ball Index {i}:")

                        # Check if a corresponding ball exists (by index) in ALL previous 3 frames
                        if i < len(f_prev1.balls) and i < len(f_prev2.balls) and i < len(f_prev3.balls):
                            # Get centers if they exist
                            center_new = f_new.get_ball_center(i)
                            center_prev1 = f_prev1.get_ball_center(i)
                            center_prev2 = f_prev2.get_ball_center(i)
                            center_prev3 = f_prev3.get_ball_center(i)

                            # Ensure all centers were retrieved successfully
                            if all(c is not None for c in [center_new, center_prev1, center_prev2, center_prev3]):
                                # Calculate movement distances for each step
                                dist_N_N1 = calculate_distance(center_new, center_prev1)
                                dist_N1_N2 = calculate_distance(center_prev1, center_prev2)
                                dist_N2_N3 = calculate_distance(center_prev2, center_prev3)

                                print(f"    Centers: N={center_new}, N-1={center_prev1}, N-2={center_prev2}, N-3={center_prev3}")
                                print(f"    Distances: N<-N-1={dist_N_N1:.1f}, N-1<-N-2={dist_N1_N2:.1f}, N-2<-N-3={dist_N2_N3:.1f}")

                                # Apply the STRICT movement condition (movement >= threshold in ALL steps)
                                if (dist_N_N1 >= MOVEMENT_THRESHOLD_PIXELS and
                                    dist_N1_N2 >= MOVEMENT_THRESHOLD_PIXELS and
                                    dist_N2_N3 >= MOVEMENT_THRESHOLD_PIXELS):

                                    print(f"    ---> Ball {i}: CONSISTENT Movement detected across 4 frames (Threshold: {MOVEMENT_THRESHOLD_PIXELS}). Marked as REAL.")
                                    real_ball_indices_in_frame.add(i) # Mark as 'real' under the new stricter rule

                                    # Check if this 'real' ball is inside the goal of the *current* frame
                                    if is_point_inside_bbox(center_new, f_new.goal):
                                        print(f"    !!!!!! Goal Condition Met: Real Ball {i} (consistent movement) is inside Goal Bbox !!!!!!")
                                        goal_detected_in_frame = True
                                        # Optional: break inner loop if one goal is enough per frame
                                        # break # Un-comment if finding one goal per frame is sufficient
                                else:
                                     print(f"    ---> Ball {i}: Movement condition NOT met across all steps.")
                            else:
                                print(f"    ---> Ball {i}: Could not retrieve center for one or more frames.")
                        else:
                             print(f"    ---> Ball {i}: No corresponding ball found (by index {i}) across all 3 previous frames (Sizes: N-1={len(f_prev1.balls)}, N-2={len(f_prev2.balls)}, N-3={len(f_prev3.balls)}).")

                        # Exit the ball loop early if a goal condition has already been met for this frame
                        if goal_detected_in_frame:
                            print("    Goal detected for this frame, stopping ball checks.")
                            break
                    # End of ball loop for the current frame
                # ==================================================================
                # END OF STRICT 4-FRAME TRACKING LOGIC
                # ==================================================================

                # 4. Update Prediction Window
                prediction_window.append(1 if goal_detected_in_frame else 0)
                print(f"Prediction Window: {list(prediction_window)}, Sum={sum(prediction_window)}")

                # 5. Annotate the processed frame (including 'real' ball status)
                annotated_img = annotate_frame(current_frame_obj, real_ball_indices_in_frame)
                annotated_img_for_display = annotated_img # Update display image

                # Update the frame in the video_save_stack with the annotated version
                # Find the corresponding original frame and replace it (simple approach: replace last)
                if video_save_stack: # Check if stack is not empty
                    video_save_stack[-1] = annotated_img # Replace the last frame (which was the original img)

                # 6. Check Goal Confirmation & Save Image
                if sum(prediction_window) >= GOAL_CONFIRMATION_THRESHOLD:
                    # Trigger only once per confirmation event by checking save_video_pending
                    if not save_video_pending:
                         goal_image_counter += 1
                         output_filename = f"goal_confirmed_{goal_image_counter}_frame_{current_frame_obj.frame_number}.jpg"
                         output_path = os.path.join(OUTPUT_DIR_IMAGES, output_filename)
                         # Save the *annotated* image
                        #  cv2.imwrite(output_path, annotated_img)
                        #  print(f"*** Goal Confirmed! Saving image: {output_path} ***")

                         # Trigger video saving sequence
                         save_video_pending = True
                         frames_recorded_after_trigger = 0 # Reset counter for this new trigger


            # --- Display ---
            # Show the latest annotated frame if processed, otherwise the original
            # Resize for display if needed
            display_height = 720 # Or calculate based on aspect ratio
            display_width = int(annotated_img_for_display.shape[1] * (display_height / annotated_img_for_display.shape[0]))
            display_img = cv2.resize(annotated_img_for_display, (display_width, display_height))
            cv2.imshow("Processed Frame", display_img)

            # Check for 'q' key press to exit
            if cv2.waitKey(1) & 0xFF == ord('q'):
                 print("Exit requested by user.")
                 break

            # --- Video Saving Logic ---
            if save_video_pending:
                frames_recorded_after_trigger += 1
                # Check if enough frames are recorded *after* the trigger point
                if frames_recorded_after_trigger >= VIDEO_SAVE_FRAMES_AFTER_TRIGGER:
                    video_clip_counter += 1
                    # Collect frames from the buffer for the clip
                    frames_to_save_list = list(video_save_stack) # Convert deque to list for saving
                    # Pass necessary parameters to save function
                    save_video_clip(frames_to_save_list, video_clip_counter, fps_video / FRAME_PROCESSING_INTERVAL, frame_width, frame_height) # Save at processed FPS rate
                    save_video_pending = False # Reset trigger
                    frames_recorded_after_trigger = 0 # Reset counter
                    # Optional: Clear buffer after saving? Depends if overlap is desired
                    # video_save_stack.clear() # Uncomment to prevent overlap in saved clips


    except Exception as e:
        print(f"\n--- An unhandled error occurred during processing ---")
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

        if vid.isOpened():
            vid.release()
            print("Video capture released.")
        cv2.destroyAllWindows()
        print("OpenCV windows closed.")
        print("Cleanup complete.")