import os
import cv2
import numpy as np
from collections import deque
import time

# Set the buffer duration in seconds
buffer_duration = 15

# Create a buffer of frames
frame_buffer = deque()

# Open the camera
cap = cv2.VideoCapture(0)

# Check if the camera was successfully opened
if not cap.isOpened():
    print("Error opening camera")
    exit()

# Get the video width and height
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# Get the camera frame rate
fps = cap.get(cv2.CAP_PROP_FPS)

# Define the codec and create VideoWriter object to save the buffer frames
fourcc = cv2.VideoWriter_fourcc(*"XVID")  # Use XVID codec
output_directory = os.path.expanduser("~/buffer")
os.makedirs(output_directory, exist_ok=True)

# Generate a unique file name for the output video
output_filename = "buffer_video.mkv"
output_path = os.path.join(output_directory, output_filename)
# Use MKV format
out = None

# Start capturing frames
start_time = time.time()
while True:
    # Read the next frame from the camera
    ret, frame = cap.read()

    # Break the loop if no frame is captured
    if not ret:
        break

    # Append the frame to the buffer
    frame_buffer.append(frame)

    # Calculate elapsed time for the current frame
    elapsed_time = time.time() - start_time

    # Update buffer based on buffer duration
    while elapsed_time > buffer_duration and len(frame_buffer) > 0:
        frame_buffer.popleft()
        start_time += 1 / fps
        elapsed_time = time.time() - start_time

    # Write the buffered frames to the output file
    if out is None and elapsed_time >= buffer_duration:
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        for buffered_frame in frame_buffer:
            out.write(buffered_frame)

    # Display the frame
    cv2.imshow("Camera", frame)
    print(fps)

    # Check for keyboard input
    key = cv2.waitKey(1) & 0xFF

    # Exit the loop if 'q' is pressed
    if key == ord('q'):
        break

# Write any remaining frames in the buffer to the output file
if out is not None:
    for buffered_frame in frame_buffer:
        out.write(buffered_frame)

# Release the camera, writer, and destroy the window
cap.release()
if out is not None:
    out.release()
cv2.destroyAllWindows()

print("Buffer of {} seconds written to: {}".format(buffer_duration, output_path))