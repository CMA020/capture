from collections import deque
import os
import cv2
import numpy as np
import multiprocessing
global out
import time
import keyboard
global stack1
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

    global out
    global stack1
    print("tread")

    while True:
        key1 = cv2.waitKey(1) & 0xFF
        # if key1 == ord('d'):
        if time.time()-a > 15:
            print("processing")
            time.sleep(1.5)

            data = info.get()
            print(np.shape(data))
            

            for img in data:
                out.write(img)

            out.release()
            break

    print("done")





def camera(info):
    global stack1
    while True:
        # Read the next frame from the camera
        ret, frame = cap.read()
        stack1.append(frame)
        #print(np.shape(stack1))
        info.put(list(stack1))

        # Calculate elapsed time for the current frame

        cv2.imshow("Camera", frame)
        cv2.waitKey(1)
        # Check for keyboard input
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
    cap.release()

    cv2.destroyAllWindows()

if __name__ =='__main__':
    info = multiprocessing.Queue()
    x1 = multiprocessing.Process(target=tread, args=(info,))
    x2 = multiprocessing.Process(target=camera, args=(info,))
    a=time.time()
    x2.start()
    x1.start()


