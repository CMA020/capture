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
import mediapipe as mp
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


class handDetector():
    def __init__(self, mode=False, maxHands=2, detectionCon=0.5, trackCon=0.5):
        self.mode = mode
        self.maxHands = maxHands
        self.detectionCon = detectionCon
        self.trackCon = trackCon

        self.mpHands = mp.solutions.hands
        self.hands = self.mpHands.Hands(self.mode, self.maxHands,
                                        self.detectionCon, self.trackCon)
        self.mpDraw = mp.solutions.drawing_utils

    def findHands(self, img, draw=True):
        imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        self.results = self.hands.process(imgRGB)
        # print(results.multi_hand_landmarks)

        if self.results.multi_hand_landmarks:
            for handLms in self.results.multi_hand_landmarks:
                if draw:
                    self.mpDraw.draw_landmarks(img, handLms,
                                               self.mpHands.HAND_CONNECTIONS)
        return img

    def findPosition(self, img, handNo=0, draw=True):

        lmList = []
        if self.results.multi_hand_landmarks:
            myHand = self.results.multi_hand_landmarks[handNo]
            for id, lm in enumerate(myHand.landmark):
                # print(id, lm)
                h, w, c = img.shape
                cx, cy = int(lm.x * w), int(lm.y * h)
                # print(id, cx, cy)
                lmList.append([id, cx, cy])
                if draw:
                    cv2.circle(img, (cx, cy), 15, (255, 0, 255), cv2.FILLED)

        return lmList

def tread(info):
    global out
    global stack1
    print("tread")
    detector = handDetector()
    while True:
        ret, frame = cap.read()


        img = detector.findHands(frame)
        lmList = detector.findPosition(img)
        cv2.imshow("Camera", frame)
        cv2.waitKey(1)
        if pyautogui.keyDown('a'):
            time.sleep(2)
            flag=1
            info.put(flag)
            print(flag)
            print("sent")
    cap.release()

    cv2.destroyAllWindows()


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


        # Check for keyboard input

        #key = cv2.waitKey(1) & 0xFF
        #if key == ord('q'):
            #break

info = multiprocessing.Queue()
x1 = multiprocessing.Process(target=tread, args=(info,))
x2 = multiprocessing.Process(target=camera, args=(info,))
if __name__ == '__main__':

    a = time.time()
    x1.start()
    x2.start()

