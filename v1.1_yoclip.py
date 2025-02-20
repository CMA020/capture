import torch
import cv2
import os
from ultralytics import YOLO
from time import sleep
from transformers import CLIPProcessor, CLIPModel
from PIL import Image
from collections import deque
import time

# YOLO model setup
model = YOLO(os.path.expanduser("/home/cma/capture/last_1920_FB_2_26.pt"))

# Print YOLO class names and indexes
print("YOLO Class Names and Indexes:")
for idx, class_name in enumerate(model.names.values()):
    print(f"Index {idx}: {class_name}")

# CLIP setup
weights_path = "/home/cma/Downloads/classifier weights"  # Update this path
clip_model = CLIPModel.from_pretrained(weights_path)
clip_processor = CLIPProcessor.from_pretrained(weights_path)
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
clip_model = clip_model.to(device)
clip_model.eval()

# Global variables
vid = cv2.VideoCapture("/home/cma/capture/Barcelona 5 x 0 Real Madrid ● La Liga 10_11 Extended Goals & Highlights HD.mp4")
goal_counter = 0
frame_counter = 0
rows, cols = 0, 0
class1_coords = None
last_person_coords = None
last_clip_prediction_frame = 0
clip_cooldown = 30  # Changed from 180 to 30

# Frame stack
frame_stack = deque(maxlen=150)

# Video saving setup
fourcc = cv2.VideoWriter_fourcc(*"XVID")
output_directory = os.path.expanduser("~/buffer")
os.makedirs(output_directory, exist_ok=True)
video_counter = 0

def predict(img):
    global class1_coords, last_person_coords, frame_counter, last_clip_prediction_frame, rows, cols

    results = model(img, imgsz=(1920, 1080), show=False)
    
    person_detected = False
    for result in results:
        boxes = result.boxes

        for box in boxes:
            cls = int(box.cls)
            x, y, w, h = map(int, box.xywh[0])

            if cls == 1:  # Store coordinates of class 1 object
                class1_coords = (x, y, w, h)
            if cls == 0:  # Person class
                person_detected = True
                last_person_coords = (x, y, w, h)

    # Use last known coordinates if objects are not detected
    if not person_detected and last_person_coords:
        x, y, w, h = last_person_coords
    elif not person_detected:
        x, y, w, h = cols // 2, rows // 2, 100, 200  # Default values

    # Process with CLIP if cooldown period has passed
    if frame_counter - last_clip_prediction_frame >= clip_cooldown:
        coords_to_use = class1_coords if class1_coords else (x, y, w, h)
        return process_with_clip(img, coords_to_use)
    else:
        return 1, 0.0  # Return non-goal prediction with 0 confidence if in cooldown

def process_with_clip(img, coords):
    global last_clip_prediction_frame
    global goal_counter
    x, y, w, h = coords
    x1, y1 = max(0, x - int(w * 0.7)), max(0, y - int(h * 0.4))
    x2, y2 = min(cols, x + int(w * 1.7)), min(rows, y + int(h * 1.4))

    cropped_img = img[y1:y2, x1:x2]
    pil_img = Image.fromarray(cv2.cvtColor(cropped_img, cv2.COLOR_BGR2RGB))
    
    # Process image with CLIP
    inputs = clip_processor(text=["football inside footballpost", "no goal"], images=pil_img, return_tensors="pt", padding=True)
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = clip_model(**inputs)
        logits_per_image = outputs.logits_per_image
        probs = logits_per_image.softmax(dim=1)
        
    predicted_class = torch.argmax(probs, dim=1).item()
    confidence = probs[0][predicted_class].item()
    
    print(f"CLIP prediction: {predicted_class}, Confidence: {confidence:.4f}")
    
    if predicted_class == 0 and confidence > 0.6:  # "football inside footballpost" prediction with confidence > 0.6
        output_directory = "/home/cma/capture/goal_preds"
        goal_counter += 1
        output_filename = f"goal_{goal_counter}_conf_{confidence:.4f}.jpg"
        output_path = os.path.join(output_directory, output_filename)
        cv2.imwrite(output_path, img)
        print(f"Saved goal frame: {output_filename}")
        last_clip_prediction_frame = frame_counter
        
    return predicted_class, confidence

def save_video(frames, counter, confidence):
    global rows, cols
    output_filename = f"{counter}_conf_{confidence:.4f}.mkv"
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
    pending_confidence = 0.0
    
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
                prediction, confidence = predict(img)
                if prediction == 0 and confidence > 0.6:
                    print("Football inside footballpost detected")
                    time.sleep(2)  # Only save if goal prediction with high confidence
                    save_pending = True
                    pending_confidence = confidence
                    frames_after_prediction = 0
                
            if save_pending:
                frames_after_prediction += 1
                if frames_after_prediction >= 45:
                    video_counter += 1
                    save_video(frame_stack, video_counter, pending_confidence)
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