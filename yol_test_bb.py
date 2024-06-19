from ultralytics import YOLO
import os
import cv2
import numpy as np
import multiprocessing
from collections import deque
stack2 = deque(maxlen=75)
stack1 = deque(maxlen=225)
from queue import Empty
from ultralytics import YOLO
import numpy as np
from pyfirmata import Arduino,SERVO,util
from time import sleep
frame_counter=0
#model = YOLO(os.path.expanduser('~/Downloads/P_1920_31_4.pt'))
port = '/dev/ttyACM0'
pin= 10
board=Arduino(port)
board.digital[pin].mode=SERVO
global flag
flag=0

global pos,t1
t1=0
pos = 90

global x,y,w,h,a,b,c,d,n
x=0
y=0
w=0
h=0
a=0
b=0
c=0
d=0

output_directory = os.path.expanduser("~/buffer")
os.makedirs(output_directory, exist_ok=True)
import time
from collections import deque
fps = 15

width = 1920
height = 1080
n=0
fourcc = cv2.VideoWriter_fourcc(*"XVID")  
threshold1 = 160
threshold2 = 550
from threading import Thread

msg="he"
import torch

def rotateservo(pin,angle):
    board.digital[pin].write(angle)
    sleep(0.15)


#model = YOLO(os.path.expanduser('~/Pictures/last_BBM_8_14.pt'))
#cap = cv2.VideoCapture(0)

#cap = cv2.VideoCapture(os.path.expanduser('~/Pictures/1.webm'))
model = YOLO(os.path.expanduser('~/Downloads/last_BBS_25_11.pt'))
#cap = cv2.VideoCapture(0)

cap = cv2.VideoCapture(os.path.expanduser('~/Downloads/vids/14.mp4'))
def predict(img):
    global x, y, w, h, a, b, c, d,pos,flag,t1,stack2,n
    print("helo")
    if img is not None:
        rows, cols, _ = img.shape

        results = model(img, imgsz=(1920, 1080), show=True, conf=0.7)

        for result in results:
            boxes = result.boxes  # Boxes object for bbox outputs
            masks = result.masks  # Masks object for segmentation masks outputs
            keypoints = result.keypoints  # Keypoints object for pose outputs
            probs = result.probs  # Pr
            for res in results:
                boxes = res.boxes  # get the predicted boxes
                for box in boxes:
                    # print(box.xywh)
                    if (int(box.cls) == 0):
                        x = int(box.xywh[0][0])
                        y = int(box.xywh[0][1])
                        w = int(box.xywh[0][2])
                        h = int(box.xywh[0][3])
                        i = int(box.cls)
                        print("doing")
                        print(cols)
                        print(x)
                        # if (x < ((cols / 2) + 5) and x>( (cols / 2) - 5)):
                        #     break

                        if (((cols / 2) - 5) < x < ((cols / 2) + 5)):
                            flag = 1
                        elif (x < ((cols / 2) + 2)):
                            pos = pos + 10
                            rotateservo(10, pos)


                        elif (x < ((cols / 2) + 2)):
                            pos = pos - 10
                            rotateservo(10, pos)

                    if (int(box.cls) == 1):
                        flag = 1
                        t1 = time.time()


                    if (flag == 1 and time.time() - t1 >0.5):
                        print("goal")
                        # flag = 0
                        # output_filename2 = "read.mkv"
                        # output_path2 = os.path.join(output_directory, output_filename2)
                        # out2 = cv2.VideoWriter(output_path2, fourcc, fps, (width, height))
                        # print("writing")
                        # for frame2 in stack2:
                        #     # cv2.imshow("daawds",frame2)
                        #     # cv2.waitKey(0)
                        #     out2.write(frame2)
                        # out2.release()

                        n += 1  # Increment the filename counter
                        output_filename = f"{n}.mkv"
                        output_path = os.path.join(output_directory, output_filename)
                        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

                        for frame1 in stack2:
                            out.write(frame1)
                        out.release()




def camera1():
    frame_counter = 0
    global stack2


    while True:

        ret, frame = cap.read()
        #print("camera1")
        frame_counter += 1  # Increment the frame counter
        stack2.append(frame)
        if frame_counter % 4 == 0:
            predict(frame)
            if frame is None :
                break

            #cv2.imshow("asd",frame)


if __name__ == '__main__':
    camera1()