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

stack1 = deque(maxlen=225)
model = YOLO(os.path.expanduser('/home/cma/capture/yolov8m-football.pt'))
# model = YOLO(os.path.expanduser('/home/cma/Downloads/best_1_p2m.pt'))


#cap = cv2.VideoCapture(0)

cap = cv2.VideoCapture(os.path.expanduser('/home/cma/Downloads/real10.mp4'))

def predict(img):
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
    #
    #             print("helo")
    #             # msg = c
    #             # pub.publish(msg)
    #
    #             # rate.sleep()


def camera1():
    frame_counter = 0


    while True:

        ret, frame = cap.read()
        print("camera1")
        frame_counter += 1  # Increment the frame counter
        # gray_image = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # edges = cv2.Canny(gray_image, threshold1, threshold2)
        # bgr_image = np.zeros((edges.shape[0], edges.shape[1], 3), dtype=np.uint8)
        #
        # # Set all three channels (B, G, and R) to the same values as the grayscale channel
        # bgr_image[:, :, 0] = edges  # Blue channel
        # bgr_image[:, :, 1] = edges  # Green channel
        # bgr_image[:, :, 2] = edges  # Re
        # Process the frame only when the counter is divisible by 3
        if frame_counter % 3 == 0:
            model.predict(frame, save=False, show=True)
            #cv2.imshow("asd",frame)


if __name__ == '__main__':
    # s = multiprocessing.Process(target=quit, args=(queue,))
    camera1()