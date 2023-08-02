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
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from mediapipe import solutions
from mediapipe.framework.formats import landmark_pb2
cap = cv2.VideoCapture(0)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
MARGIN = 10  # pixels
FONT_SIZE = 1
FONT_THICKNESS = 1
HANDEDNESS_TEXT_COLOR = (88, 205, 54)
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
# STEP 2: Create an HandLandmarker object.
base_options = python.BaseOptions(model_asset_path=os.path.expanduser('~/Downloads/hand_landmarker.task'))
options = vision.HandLandmarkerOptions(base_options=base_options,
                                       num_hands=2)
detector = vision.HandLandmarker.create_from_options(options)

# STEP 3: Load the input image.


# STEP 4: Detect hand landmarks from the input image.

def draw_landmarks_on_image(rgb_image, detection_result):
  hand_landmarks_list = detection_result.hand_landmarks
  handedness_list = detection_result.handedness
  annotated_image = np.copy(rgb_image)

  # Loop through the detected hands to visualize.
  for idx in range(len(hand_landmarks_list)):
    hand_landmarks = hand_landmarks_list[idx]
    handedness = handedness_list[idx]

    # Draw the hand landmarks.
    hand_landmarks_proto = landmark_pb2.NormalizedLandmarkList()
    hand_landmarks_proto.landmark.extend([
      landmark_pb2.NormalizedLandmark(x=landmark.x, y=landmark.y, z=landmark.z) for landmark in hand_landmarks
    ])
    solutions.drawing_utils.draw_landmarks(
      annotated_image,
      hand_landmarks_proto,
      solutions.hands.HAND_CONNECTIONS,
      solutions.drawing_styles.get_default_hand_landmarks_style(),
      solutions.drawing_styles.get_default_hand_connections_style())

    # Get the top left corner of the detected hand's bounding box.
    height, width, _ = annotated_image.shape
    x_coordinates = [landmark.x for landmark in hand_landmarks]
    y_coordinates = [landmark.y for landmark in hand_landmarks]
    text_x = int(min(x_coordinates) * width)
    text_y = int(min(y_coordinates) * height) - MARGIN

    # Draw handedness (left or right hand) on the image.
    cv2.putText(annotated_image, f"{handedness[0].category_name}",
                (text_x, text_y), cv2.FONT_HERSHEY_DUPLEX,
                FONT_SIZE, HANDEDNESS_TEXT_COLOR, FONT_THICKNESS, cv2.LINE_AA)

  return annotated_image

def tread(info):
    global out
    global stack1
    print("tread")

    while True:

        ret, frame = cap.read()
        numpy_frame = np.asarray(frame)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=numpy_frame)
        detection_result = detector.detect(image)
        annotated_image = draw_landmarks_on_image(frame, detection_result)
        cv2.imshow("Annotated Image", annotated_image)
        cv2.imshow("cam",frame)
        cv2.waitKey(1)
        if time.time()-a >20:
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
            print("")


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

