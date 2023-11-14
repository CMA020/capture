from ultralytics import YOLO
import os
import cv2
import numpy as np
import multiprocessing

import time
from collections import deque

threshold1 = 160
threshold2 = 550
from threading import Thread
out = None
msg="he"
import torch
global frame


stack1 = deque(maxlen=225)
model = YOLO(os.path.expanduser('~/Downloads/D_1920_12_22(0289).pt'))
cap = cv2.VideoCapture(0)

def predict(img):
    print("helo")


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
    #
    #             print("helo")
    #             # msg = c
    #             # pub.publish(msg)
    #
    #             # rate.sleep()


def camera1():
    global frame
    frame_counter = 0



    while True:
        ret, frame = cap.read()
        cv2.imwrite("output_image.jpg", frame)
        frame_counter+=1
        if (frame_counter%3==0):
            model.predict(frame, save=True, show=True)







if __name__ == '__main__':

    camera1()