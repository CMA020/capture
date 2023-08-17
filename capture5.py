from collections import deque
import os
import cv2
import numpy as np
import multiprocessing

global out
import time

cap = cv2.VideoCapture(0)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# Get the camera frame rate
fps = cap.get(cv2.CAP_PROP_FPS)
out = None
stack1 = deque(maxlen=450)
fourcc = cv2.VideoWriter_fourcc(*"XVID")  # Use XVID codec
output_directory = os.path.expanduser("~/buffer")
os.makedirs(output_directory, exist_ok=True)

# Generate a unique file name for the output video
output_filename = "buffer_video.mkv"
output_path = os.path.join(output_directory, output_filename)
out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))


def camera():
    a=time.time()
    while True:
        ret, frame = cap.read()

        stack1.append(frame)
        cv2.imshow("Camera", frame)

        key = cv2.waitKey(1) & 0xFF
        if (time.time()-a>15):
            for img in stack1:
                out.write(img)
            out.release()
            continue
    cap.release()

    cv2.destroyAllWindows()

if __name__ == '__main__':
    camera()
