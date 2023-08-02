import cv2
import numpy as np
from collections import deque
import time
import os
buffer_duration = 15

# Create a buffer of frames
buffer_size = int(30 * buffer_duration)  # Assuming a frame rate of 30 fps
frame_buffer = deque(maxlen=buffer_size)
fourcc = cv2.VideoWriter_fourcc(*'XVID')  # Change the codec as needed
output_directory = os.path.expanduser("~/buffer")
os.makedirs(output_directory, exist_ok=True)

# Generate a unique file name for the output video
output_filename = "buffer_video.mkv"
output_path = os.path.join(output_directory, output_filename)

def splitter(img):
    cv2.rectangle(img,[119,0], [120,479], (0,255,0), 1)
    cv2.rectangle(img, [519, 0], [520, 479], (0, 255, 0), 1)

def buffer(cap,fps):
    width = cap.shape[1]
    height =cap.shape[0]

    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    frame_buffer.append(cap)

    # Write the frame to the output file
    out.write(cap)


# Create a VideoCapture object to read from the camera
cap = cv2.VideoCapture(0)

# Check if the camera was successfully opened
if not cap.isOpened():
    print("Error opening camera")
    exit()

# Read and display frames from the camera
while True:
    # Read the next frame
    ret, frame = cap.read()
    fps = cap.get(cv2.CAP_PROP_FPS)

    height, width, channels = frame.shape
    splitter(frame)
    buffer(frame,fps)
    cv2.imshow('Camera', frame)
    key = cv2.waitKey(1) & 0xFF

    # Exit the loop if 'q' is pressed
    if key == ord('q'):
        break

    # Break the loop if no frame is captured
    if not ret:
        break

    # Display the frame in a window


    # Exit the loop if 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release the camera and close the window
cap.release()

cv2.destroyAllWindows()