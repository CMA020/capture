import torch
import cv2
import os
from ultralytics import YOLO
from pyfirmata import Arduino, SERVO
from time import sleep
import torchvision.models as models
from torchvision import transforms
from PIL import Image
import torch.nn as nn
from collections import deque
import time
# YOLO model setup
model = YOLO(os.path.expanduser("/home/cma/capture/last_1920_FB_2_26.pt"))

# Print YOLO class names and indexes
print("YOLO Class Names and Indexes:")
for idx, class_name in enumerate(model.names.values()):
    print(f"Index {idx}: {class_name}")

# ResNet setup
resnet50 = models.resnet50(pretrained=False)
num_ftrs = resnet50.fc.in_features
resnet50.fc = nn.Linear(num_ftrs, 2)
saved_state_dict = torch.load('/home/cma/capture/best_model_goal_4.pth')
resnet50.load_state_dict(saved_state_dict)
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
resnet50 = resnet50.to(device)
resnet50.eval()

# Transformations for ResNet input
transformers = transforms.Compose([
    transforms.Resize((600, 700)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# # Arduino setup
# port = '/dev/ttyACM0'
# pin = 10
# board = Arduino(port)
# board.digital[pin].mode = SERVO

# Global variables
#vid = cv2.VideoCapture('/home/cma/capture/og_capture/VID_20240714_213315.mp4')
vid=cv2.VideoCapture("/home/cma/capture/Barcelona 5 x 0 Real Madrid ● La Liga 10_11 Extended Goals & Highlights HD.mp4")
goal_counter=0
frame_counter = 0
rows, cols = 0, 0
pos = 90
class1_coords = None
last_person_coords = None
last_resnet_prediction_frame = 0
resnet_cooldown = 180

# Frame stack
frame_stack = deque(maxlen=150)

# Video saving setup
fourcc = cv2.VideoWriter_fourcc(*"XVID")
output_directory = os.path.expanduser("~/buffer")
os.makedirs(output_directory, exist_ok=True)
video_counter = 0

# def rotateservo(pin, angle):
#     board.digital[pin].write(angle)
#     sleep(0.15)

def predict(img):
    global pos, class1_coords, last_person_coords, frame_counter, last_resnet_prediction_frame, rows, cols

    results = model(img, imgsz=(1920, 1080), show=False)
    
    person_detected = False
    for result in results:
        boxes = result.boxes

        for box in boxes:
            cls = int(box.cls)
            x, y, w, h = map(int, box.xywh[0])

            print(f"Detected: Index {cls}: {model.names[cls]}")

            if cls == 1:  # Store coordinates of class 1 object
                class1_coords = (x, y, w, h)
                print("post")
            if cls == 0:  # Person class
                person_detected = True
                last_person_coords = (x, y, w, h)
                print("ball")

    # Use last known coordinates if objects are not detected
    if not person_detected and last_person_coords:
        x, y, w, h = last_person_coords
    elif not person_detected:
        # If we have no last known coordinates, use default values
        x, y, w, h = cols // 2, rows // 2, 100, 200  # Default values

    # Adjust servo based on person position
    # if x < (cols / 2):
    #     pos = min(180, pos + 2)
    # elif x > (cols / 2):
    #     pos = max(0, pos - 2)
    # rotateservo(10, pos)

    print("here")
    # Always process with ResNet, using last known or default coordinates if necessary
    if frame_counter - last_resnet_prediction_frame >= resnet_cooldown:
        coords_to_use = class1_coords if class1_coords else (x, y, w, h)
        return process_with_resnet(img, coords_to_use)
    else:
        print("cooldown")
        return 2  # Return 2 if in cooldown period

def process_with_resnet(img, coords):
    global last_resnet_prediction_frame
    global goal_counter
    x, y, w, h = coords
    x1, y1 = max(0, x - int(w * 0.7)), max(0, y - int(h * 0.4))
    x2, y2 = min(cols, x + int(w * 1.7)), min(rows, y + int(h * 1.4))

    cropped_img = img[y1:y2, x1:x2]
    pil_img = Image.fromarray(cv2.cvtColor(cropped_img, cv2.COLOR_BGR2RGB))
    image_tensor = transformers(pil_img).unsqueeze(0).to(device)
    print("outsideres")
    with torch.no_grad():
        output = resnet50(image_tensor)
        _, predicted = torch.max(output.data, 1)
        predicted_class = predicted.item()
    print("insideres")
    print(f"ResNet prediction: {predicted_class}")
    output_directory="/home/cma/capture/goal_preds"
    
    if predicted_class == 0:
        goal_counter += 1
        output_filename = f"goal_{goal_counter}.jpg"
        output_path = os.path.join(output_directory, output_filename)
        cv2.imwrite(output_path, img)
        print(f"Saved goal frame: {output_filename}")
        last_resnet_prediction_frame = frame_counter
        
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
    save_pending = False  # Flag to indicate if we're waiting to save
    start_time = time.time()  # Record the start time
    frame_count = 0  # Counter for processed frames
    
    try:
        while True:
            ret, img = vid.read()
            if not ret:
                break

            frame_count += 1  # Increment frame counter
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
        end_time = time.time()  # Record the end time
        total_time = end_time - start_time
        fps = frame_count / total_time
        
        print(f"Total processing time: {total_time:.2f} seconds")
        print(f"Total frames processed: {frame_count}")
        print(f"Average FPS: {fps:.2f}")
        
        vid.release()
        cv2.destroyAllWindows()