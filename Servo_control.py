# Ultralytics YOLO 🚀, AGPL-3.0 license

import torch
import cv2
import os
from ultralytics import YOLO
from pyfirmata import Arduino,SERVO,util
from time import sleep
model = YOLO(os.path.expanduser('~/Downloads/yolov8s.pt'))
vid = cv2.VideoCapture(0)
frame_counter=0
global rows,cols,pos
rows=0
cols=0
port = '/dev/ttyACM0'
pin= 10
board=Arduino(port)
board.digital[pin].mode=SERVO
flag=0
global pos
pos = 90
def rotateservo(pin,angle):
    board.digital[pin].write(angle)
    sleep(0.15)



def predict(img):
    global pos
    """Runs YOLO model inference on input image(s)."""
    results = model(img, imgsz=(1920,1080),show=True)

    for result in results:
        boxes = result.boxes  # Boxes object for bbox outputs
        masks = result.masks  # Masks object for segmentation masks outputs
        keypoints = result.keypoints  # Keypoints object for pose outputs
        probs = result.probs  # Pr
        for res in results:
            boxes = res.boxes  # get the predicted boxes
            for box in boxes:
                # print(box.xywh)
                if (int(box.cls) == 67):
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

                    if (x < ((cols / 2))):
                        pos = pos + 2
                        rotateservo(10, pos)
                        print("hadijaidj")
                        # sleep(0.01)
                        break
                    elif (x > ((cols / 2))):
                        pos = pos - 2
                        rotateservo(10, pos)
                        print("hadijaidj")
                        # sleep(0.01)
                        break






if __name__ == '__main__':


    while True:
        global img
        ret, img = vid.read()
        rows, cols, _ = img.shape

        # Display the resulting frame
        #cv2.imshow('frame', img)
        frame_counter += 1  # Increment the frame counter

        # Process the frame only when the counter is divisible by 3
        if frame_counter % 4 == 0:
            predict(img)
        # the 'q' button is set as the
        # quitting button you may use any
        # desired button of your choice
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break


