from collections import deque
import os
import cv2
import numpy as np
import multiprocessing
import pyautogui
global out
import time
import keyboard
flag=0
global stack1
cap = cv2.VideoCapture(0)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# Get the camera frame rate
fps = cap.get(cv2.CAP_PROP_FPS)
out = None
stack1 = deque(maxlen=150)
fourcc = cv2.VideoWriter_fourcc(*"XVID")  # Use XVID codec
output_directory = os.path.expanduser("~/buffer")
os.makedirs(output_directory, exist_ok=True)

# Generate a unique file name for the output video
output_filename = "buffer_video.mkv"
output_path = os.path.join(output_directory, output_filename)
out = cv2.VideoWriter(output_path, fourcc, fps/2, (width, height))


def tread(info):
    global out
    global stack1
    print("tread")

    while True:
        # flag=0
        # info.put(flag)
        if pyautogui.keyDown('a'):
            time.sleep(2)
            flag=1
            info.put(flag)
            print(flag)
            print("sent")





def camera(info):
    global stack1
    while True:
        # Read the next frame from the camera
        ret, frame = cap.read()
        stack1.append(frame)
        try:
            y = info.get(block=False)
            if y == 1:
                print("processing")
                print(np.shape(stack1))
                for img in stack1:
                    out.write(img)
                out.release()
                print("done")
                break
        except:
            print("nothing")

        cv2.imshow("Camera", frame)
        cv2.waitKey(1)
        # Check for keyboard input

        #key = cv2.waitKey(1) & 0xFF
        #if key == ord('q'):
            #break
    cap.release()

    cv2.destroyAllWindows()

info = multiprocessing.Queue()
x1 = multiprocessing.Process(target=tread, args=(info,))
x2 = multiprocessing.Process(target=camera, args=(info,))
if __name__ == '__main__':

    a = time.time()
    x1.start()
    x2.start()

