import torch
import cv2
import os
from ultralytics import YOLO
from time import sleep
import torchvision.models as models
from torchvision import transforms
from PIL import Image
import torch.nn as nn
from collections import deque
import time

# YOLO model setup
model = YOLO(os.path.expanduser("/home/cma/capture/last_p2s_12_7.pt"))

# Print YOLO class names and indexes
print("YOLO Class Names and Indexes:")
for idx, class_name in enumerate(model.names.values()):
    print(f"Index {idx}: {class_name}")

# Updated ResNet setup
resnet50 = models.resnet50(weights=None)  # Updated from pretrained=False
num_ftrs = resnet50.fc.in_features
resnet50.fc = nn.Linear(num_ftrs, 2)
saved_state_dict = torch.load('/home/cma/capture/best_model_goal_4.pth')
resnet50.load_state_dict(saved_state_dict)
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
resnet50 = resnet50.to(device)
resnet50.eval()

# Rest of the code remains the same
transformers = transforms.Compose([
    transforms.Resize((600, 700)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Global variables
vid = cv2.VideoCapture("/home/cma/capture/manc.mp4")
goal_counter = 0
frame_counter = 0
rows, cols = 0, 0
class1_coords = None
last_person_coords = None
last_resnet_prediction_frame = 0
resnet_cooldown = 180

# Frame stack for video saving
frame_stack = deque(maxlen=150)

# Goal frame stack for saving images
goal_frame_stack = deque(maxlen=4)

# Prediction window for tracking last 4 predictions
prediction_window = deque(maxlen=20)

# Video saving setup
fourcc = cv2.VideoWriter_fourcc(*"XVID")
output_directory = os.path.expanduser("~/buffer")
goal_image_directory = os.path.expanduser("~/goal_images")
os.makedirs(output_directory, exist_ok=True)
os.makedirs(goal_image_directory, exist_ok=True)
video_counter = 0

def save_goal_frames(goal_frames):
    """
    Save goal frames as individual images
    
    Args:
        goal_frames (list): List of 4 frames to save
    """
    global goal_counter
    goal_counter += 1
    
    for i, frame in enumerate(goal_frames, 1):
        output_filename = f"goal_{goal_counter}_frame_{i}.jpg"
        output_path = os.path.join(goal_image_directory, output_filename)
        cv2.imwrite(output_path, frame)
        print(f"Saved goal frame: {output_filename}")

def predict(img):
    global pos, class1_coords, last_person_coords, frame_counter, last_resnet_prediction_frame, rows, cols, goal_frame_stack

    results = model(img, imgsz=(1920, 1080), show=False)
    
    person_detected = False
    for result in results:
        boxes = result.boxes

        for box in boxes:
            cls = int(box.cls)
            x, y, w, h = map(int, box.xywh[0])

            print(f"Detected: Index {cls}: {model.names[cls]}")

            if cls == 1:
                class1_coords = (x, y, w, h)
            if cls == 0:
                person_detected = True
                last_person_coords = (x, y, w, h)

    if not person_detected and last_person_coords:
        x, y, w, h = last_person_coords
    elif not person_detected:
        x, y, w, h = cols // 2, rows // 2, 100, 200

    if frame_counter - last_resnet_prediction_frame >= resnet_cooldown:
        coords_to_use = class1_coords if class1_coords else (x, y, w, h)
        return process_with_resnet(img, coords_to_use)
    else:
        print("cooldown")
        return 2

def process_with_resnet(img, coords):
    global last_resnet_prediction_frame, goal_counter, prediction_window, goal_frame_stack

    x, y, w, h = coords
    x1, y1 = max(0, x - int(w * 0.7)), max(0, y - int(h * 0.4))
    x2, y2 = min(cols, x + int(w * 1.7)), min(rows, y + int(h * 1.4))

    cropped_img = img[y1:y2, x1:x2]
    pil_img = Image.fromarray(cv2.cvtColor(cropped_img, cv2.COLOR_BGR2RGB))
    image_tensor = transformers(pil_img).unsqueeze(0).to(device)

    with torch.no_grad():
        output = resnet50(image_tensor)
        _, predicted = torch.max(output.data, 1)
        predicted_class = predicted.item()

    print(f"ResNet prediction: {predicted_class}")
    
    # Add prediction to window
    prediction_window.append(predicted_class)
    
    # Add frame to goal frame stack
    goal_frame_stack.append(img)
    
    # Check if we have enough predictions and if at least 3 are goals
    if len(prediction_window) == 20:
        goal_count = sum(1 for pred in prediction_window if pred == 0)
        print(f"Current prediction window: {list(prediction_window)}, Goal count: {goal_count}")
        if goal_count >= 15:
            # Ensure we have 4 frames to save
            if len(goal_frame_stack) == 4:
                save_goal_frames(list(goal_frame_stack))
            
            last_resnet_prediction_frame = frame_counter
            return 0  # Return 0 to trigger video saving
    
    return predicted_class

def save_video(frames, counter):
    global rows, cols
    output_filename = f"{counter}.mkv"
    output_path = os.path.join(output_directory, output_filename)
    out = cv2.VideoWriter(output_path, fourcc, 30, (cols, rows))
    
    for frame in frames:
        out.write(frame)
    out.release()
    print(f"Saved video: {output_filename}")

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
            frame_stack.append(img)

            frame_counter += 1
            if frame_counter % 4 == 0:
                prediction = predict(img)
                if prediction == 0:  # If ResNet predicts class 0
                    save_pending = True
                    frames_after_prediction = 0
                
            if save_pending:
                frames_after_prediction += 1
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