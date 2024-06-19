# Copyright (c) OpenMMLab. All rights reserved.
import argparse
import os.path as osp
from operator import itemgetter
from typing import Optional, Tuple
import os
import cv2
import time
import torch

import torch.multiprocessing as mp
from mmengine import Config, DictAction
from collections import deque
from mmaction.apis import inference_recognizer, init_recognizer
from mmaction.visualization import ActionVisualizer
stack2 = deque(maxlen=75)
stack1 = deque(maxlen=225)
from queue import Empty
from ultralytics import YOLO
import numpy as np
from pyfirmata import Arduino,SERVO,util
from time import sleep
frame_counter=0
model = YOLO(os.path.expanduser('~/Downloads/P_1920_31_4.pt'))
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

def writer(queue,queue2):
    stack2 = deque(maxlen=45)
    cap=cv2.VideoCapture(0)
    #cap = cv2.VideoCapture(os.path.expanduser('~/catkin_ws/src/urdf_config7/scripts/manc.mp4'))
    #cap2=cv2.VideoCapture("read.mkv")
    n = 0
    fps = 15

    width = 1920
    height = 1080

    fourcc = cv2.VideoWriter_fourcc(*"XVID")  # Use XVID codec
    output_directory = os.path.expanduser("~/buffer")
    os.makedirs(output_directory, exist_ok=True)
    frame_counter = 0

    s = time.time()
    #prediction="ba"
    stack1 = deque(maxlen=150)

    while True:
        #print("ga")
        ret, frame = cap.read()
        #cv2.imshow("frame",frame)
        cv2.waitKey(1)
        stack1.append(frame)
        stack2.append(frame)
        queue2[:] = torch.from_numpy(frame.transpose(2, 0, 1)).unsqueeze(0).to(torch.uint8).cuda()
        #model.predict(frame, save=True, show=True)
        if (int(time.time() - s) % 3 == 0 and int(time.time() - s) % 8!=0):
            output_filename2 = "read.mkv"
            output_path2 = os.path.join(output_directory, output_filename2)
            out2 = cv2.VideoWriter(output_path2, fourcc, fps, (width, height))
            print("writing")
            for frame2 in stack2:
                out2.write(frame2)
            out2.release()
        try:
            prediction = queue[0]
        except Empty:
            # Handle the case where the queue is empty
            #+print("Queue is empty, no prediction available.")
            prediction = 0
        # Continue with the rest of your program, even if the queue is empty
        # ...
        # Check if prediction is available
        if prediction is not None:
            # Process the prediction
            if (prediction == 1):
                n += 1  # Increment the filename counter
                output_filename = f"{n}.mkv"
                output_path = os.path.join(output_directory, output_filename)
                out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

                for frame1 in stack1:
                    out.write(frame1)
                out.release()
def control(queue2,queue):
    frame_counter=0
    while True:

        try:
            img = queue2
        except Empty:
            # Handle the case where the queue is empty
            # +print("Queue is empty, no prediction available.")
            img = 0
        # Continue with the rest of your program, even if the queue is empty
        # ...
        # Check if prediction is available
        if img is not None:
            flag=0
            frame_counter +=1
            if frame_counter %5==0:
                img_tensor = img.squeeze().permute(1, 2, 0).cpu().numpy()

                # Ensure pixel values are in the correct range (0 to 255 for uint8)
                img_tensor = np.clip(img_tensor, 0, 255).astype(np.uint8)

                # Convert RGB to BGR
                img_bgr = cv2.cvtColor(img_tensor, cv2.COLOR_RGB2BGR)
                img_bgr2 = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

                #cv2.imshow("ksa",img_tensor)
                rows, cols, _ =  img_tensor.shape


                results = model(img_bgr2, imgsz=(1920, 1080), show=True)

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
                                    queue[0] = 1
                                else:
                                    queue[0] = 0



if __name__ == '__main__':
    width = 640
    height = 480
    channels=3
    mp.set_start_method('spawn')
    queue =torch.zeros(10, device='cuda').share_memory_()

    queue2 = torch.zeros((1, 3, 1080, 1920), dtype=torch.uint8, device='cuda').share_memory_()

    #queue = mp.Queue()

    m = mp.Process(target=writer, args=(queue,queue2,))
    c = mp.Process(target=control, args=(queue2,queue,))
    m.start()

    c.start()


