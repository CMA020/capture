from ultralytics import YOLO
import os
import cv2
import numpy as np
import multiprocessing
global x,y,w,h,a,b,c,d
x=0
y=0
w=0
h=0
a=0
b=0
c=0
d=0


import time
from collections import deque

threshold1 = 160
threshold2 = 550
from threading import Thread
out = None
msg="he"
import torch



stack1 = deque(maxlen=225)
model = YOLO(os.path.expanduser('/home/cma/capture/last_1920_FB_2_26.pt'))
#cap = cv2.VideoCapture(0)

cap = cv2.VideoCapture(os.path.expanduser('~/Pictures/1.webm'))
def predict(img):
    global x, y, w, h, a, b, c, d
    print("helo")

    model.predict(img, save=True, show=True)

    # results = model(img)
    # for result in results:
    #     boxes = result.boxes  # Boxes object for bbox outputs
    #     masks = result.masks  # Masks object for segmentation masks outputs
    #     keypoints = result.keypoints  # Keypoints object for pose outputs
    #     probs = result.probs  # Probs object for classification outputs
    #
    #     for box in boxes:
    #         # print(box.xywh)
    #         if (int(box.cls) == 0):
    #             x = int(box.xywh[0][0])
    #             y = int(box.xywh[0][1])
    #             w = int(box.xywh[0][2])
    #             h = int(box.xywh[0][3])
    #             i = int(box.cls)
    #             #print("helo")
    #
    #         if (int(box.cls) == 2):
    #             a = int(box.xywh[0][0])
    #             c = int(box.xywh[0][1])
    #             b = int(box.xywh[0][2])
    #             d = int(box.xywh[0][3])
    #             # i = int(box.cls)
    #
    #             #print("helo")
    #     if (((x + w / 2) > (a)) and ((x + w / 2) < (a + b))):
    #         if (((y + h / 2) > (c)) and ((y + h / 2) < (c + d))):
    #             print("goal")
    #         else:
    #             print("nog")




def camera1():
    frame_counter = 0


    while True:

        ret, frame = cap.read()
        #print("camera1")
        frame_counter += 1  # Increment the frame counter

        if frame_counter % 4 == 0:
            predict(frame)
            #cv2.imshow("asd",frame)


if __name__ == '__main__':
    camera1()