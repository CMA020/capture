import torch
import cv2
import os
import numpy as np
from ultralytics import YOLO
import torchvision.models as models
from torchvision import transforms
import torch.nn as nn
import multiprocessing as mp
from queue import Empty
from collections import deque
import heapq
# YOLO model setup
model = YOLO(os.path.expanduser('/home/cma/capture/P_1920_30_3.pt'))

# ResNet setup
resnet50 = models.resnet50(weights=None)
num_ftrs = resnet50.fc.in_features
resnet50.fc = nn.Linear(num_ftrs, 2)
saved_state_dict = torch.load('/home/cma/capture/best_model_goal_3.pth')
resnet50.load_state_dict(saved_state_dict)
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
resnet50 = resnet50.to(device)
resnet50.eval()

# Transformations for ResNet input
transformers = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((600, 700)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Global variables
resnet_cooldown = 0
MAX_QUEUE_SIZE = 10
BATCH_SIZE = 4

# Video saving setup
fourcc = cv2.VideoWriter_fourcc(*"XVID")
output_directory = os.path.expanduser("~/buffer")
os.makedirs(output_directory, exist_ok=True)

def capture_frames_with_signal(frame_queue, shape_queue, start_signal_queue):
    print("Capture process started")
    vid = cv2.VideoCapture('/home/cma/capture/manc.mp4')
    frame_count = 0
    while True:
        ret, img = vid.read()
        if not ret:
            break
        frame_count += 1
        if frame_count == 1:
            shape_queue.put(img.shape)
            start_signal_queue.put(True)
            print("Start signal sent")
        frame_queue.put((frame_count, img))
        if frame_count % 100 == 0:
            print(f"Captured {frame_count} frames")
        if frame_count == BATCH_SIZE:  # Signal that frame_queue has enough items
            start_signal_queue.put(True)
             # Stop after putting BATCH_SIZE frames
    vid.release()
    print("Capture process finished initial batch")

def run_yolo(frame_queue, yolo_queue, start_signal_queue):
    print("YOLO process started")
    while True:
        try:
            item = frame_queue.get(timeout=1)
            if item is None:
                yolo_queue.put(None)
                print("YOLO process finished")
                return
            frame_count, img = item
            print("inyolo")
            if frame_count % 4 == 0:  # Process every 4th frame with YOLO
                results = model(img, imgsz=(1920, 1080), show=False)
                coords = process_yolo_results(results, img.shape)
                yolo_queue.put((frame_count, img, coords))
                print(f"YOLO processed frame {frame_count}, coords: {coords}")
            if frame_count == BATCH_SIZE:  # Signal that yolo_queue has an item
                start_signal_queue.put(True)
        except Empty:
            continue

def process_yolo_results(results, shape):
    cols, rows = shape[1], shape[0]
    class1_coords = None
    last_person_coords = None
    for result in results:
        boxes = result.boxes
        for box in boxes:
            cls = int(box.cls)
            x, y, w, h = map(int, box.xywh[0])
            if cls == 2:
                class1_coords = (x, y, w, h)
            if cls == 0:
                last_person_coords = (x, y, w, h)
    if not last_person_coords:
        last_person_coords = (cols // 2, rows // 2, 100, 200)
    return class1_coords if class1_coords else last_person_coords

def run_resnet(yolo_queue, save_queue, start_signal_queue):
    print("ResNet process started")
    last_resnet_prediction_frame = 0
    while True:
        try:
            item = yolo_queue.get(timeout=1)
            if item is None:
                save_queue.put(None)
                print("ResNet process finished")
                return
            frame_count, img, coords = item
            print(f"ResNet processing frame {frame_count}")
            if frame_count - last_resnet_prediction_frame >= resnet_cooldown:
                prediction = process_resnet(img, coords)
                print(f"Frame {frame_count}, prediction: {prediction}")
                if prediction == 0:
                    last_resnet_prediction_frame = frame_count
            else:
                prediction = 2
            save_queue.put((frame_count, img, prediction))
        except Empty:
            continue

def process_resnet(img, coords):
    x, y, w, h = coords
    x1, y1 = max(0, x - int(w * 0.7)), max(0, y - int(h * 0.4))
    x2, y2 = min(img.shape[1], x + int(w * 1.7)), min(img.shape[0], y + int(h * 1.4))
    cropped_img = img[y1:y2, x1:x2]
    image_tensor = transformers(cropped_img).unsqueeze(0).to(device)
    with torch.no_grad():
        output = resnet50(image_tensor)
        _, predicted = torch.max(output.data, 1)
    return predicted.item()

def save_video(frames, counter, shape):
    output_filename = f"{counter}.mkv"
    output_path = os.path.join(output_directory, output_filename)
    out = cv2.VideoWriter(output_path, fourcc, 30, (shape[1], shape[0]))
    for frame in frames:
        out.write(frame)
    out.release()
    print(f"Saved video: {output_filename}")

if __name__ == '__main__':
    mp.set_start_method('spawn')
    
    frame_queue = mp.Queue(maxsize=MAX_QUEUE_SIZE)
    yolo_queue = mp.Queue(maxsize=MAX_QUEUE_SIZE)
    save_queue = mp.Queue(maxsize=MAX_QUEUE_SIZE)
    shape_queue = mp.Queue()
    start_signal_queue = mp.Queue()

    capture_process = mp.Process(target=capture_frames_with_signal, args=(frame_queue, shape_queue, start_signal_queue))
    yolo_process = mp.Process(target=run_yolo, args=(frame_queue, yolo_queue, start_signal_queue))
    resnet_process = mp.Process(target=run_resnet, args=(yolo_queue, save_queue, start_signal_queue))

    # Start capture process and wait for initial batch
    capture_process.start()
    start_signal_queue.get()  # Wait for first frame
    print("Received start signal")

    shape = shape_queue.get()
    print(f"Main process got shape: {shape}")

    start_signal_queue.get()  # Wait for BATCH_SIZE frames
    print("Initial batch captured")

    # Start YOLO process
    yolo_process.start()

    # Wait for YOLO to process initial batch
    start_signal_queue.get()
    print("YOLO processed initial batch")

    # Start ResNet process
    resnet_process.start()

    # Continue capturing frames
    capture_process = mp.Process(target=capture_frames_with_signal, args=(frame_queue, shape_queue, start_signal_queue))
    capture_process.start()

    frame_stack = deque(maxlen=150)
    save_pending = False
    frames_after_prediction = 0
    video_counter = 0
    
    # Buffer to reorder frames
    frame_buffer = []
    next_frame_to_process = 1

    try:
        while True:
            try:
                item = save_queue.get(timeout=1)
                if item is None:
                    print("Received end signal from save queue")
                    break
                frame_count, img, prediction = item
                
                # Add frame to buffer
                heapq.heappush(frame_buffer, (frame_count, img, prediction))
                
                # Process frames in order
                while frame_buffer and frame_buffer[0][0] == next_frame_to_process:
                    _, img, prediction = heapq.heappop(frame_buffer)
                    frame_stack.append(img)

                    if prediction == 0:
                        save_pending = True
                        frames_after_prediction = 0
                    
                    if save_pending:
                        frames_after_prediction += 1
                        if frames_after_prediction >= 45:
                            video_counter += 1
                            save_video(frame_stack, video_counter, shape)
                            save_pending = False
                            frames_after_prediction = 0

                    next_frame_to_process += 1

                if frame_count % 100 == 0:
                    print(f"Processed {frame_count} frames in main loop")

            except Empty:
                continue

    except KeyboardInterrupt:
        print("Interrupted by user. Cleaning up...")
    finally:
        print("Cleaning up processes")
        for p in [capture_process, yolo_process, resnet_process]:
            p.terminate()
            p.join()

    print("All processes finished")
    cv2.destroyAllWindows()