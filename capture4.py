from collections import deque
import os
import cv2
import numpy as np
import multiprocessing

global out
import time
import keyboard
cap = cv2.VideoCapture(0)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# Get the camera frame rate
fps = cap.get(cv2.CAP_PROP_FPS)
out = None
stack1 = deque(maxlen=300)
fourcc = cv2.VideoWriter_fourcc(*"XVID")  # Use XVID codec
output_directory = os.path.expanduser("~/buffer")
os.makedirs(output_directory, exist_ok=True)

# Generate a unique file name for the output video
output_filename = "buffer_video.mkv"
output_path = os.path.join(output_directory, output_filename)
out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

def tread(info):
    while True:
        if time.time()-a<15:
            y=0
            info.put(y)
        else:
            y=1
            info.put(y)



def camera():
    while True:
        ret, frame = cap.read()

        stack1.append(frame)
        cv2.imshow("Camera", frame)

        key = cv2.waitKey(1) & 0xFF
        flag=info.get()
        if key == ord('q'):
            for img in stack1:
                out.write(img)
            out.release()
            continue
    cap.release()

    cv2.destroyAllWindows()


info = multiprocessing.Queue()
x1 = multiprocessing.Process(target=tread, args=(info,))
x2 = multiprocessing.Process(target=camera, args=(info,))