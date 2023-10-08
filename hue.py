import cv2
import random

def change_hue(video_path, output_path, hue_delta):
  """Changes the hue values of a video file by a given delta.

  Args:
    video_path: The path to the input video file.
    output_path: The path to the output video file.
    hue_delta: The hue delta in degrees.
  """

  cap = cv2.VideoCapture(video_path)
  out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*'mp4v'), cap.get(cv2.CAP_PROP_FPS), (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))))

  while True:
    ret, frame = cap.read()
    if not ret:
      break

    hue_shifted = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    hue_shifted[:, :, 0] += hue_delta
    hue_shifted[:, :, 0][hue_shifted[:, :, 0] > 179] -= 180
    hue_shifted[:, :, 0][hue_shifted[:, :, 0] < 0] += 180
    hue_shifted = cv2.cvtColor(hue_shifted, cv2.COLOR_HSV2BGR)

    out.write(hue_shifted)

  cap.release()
  out.release()

if __name__ == "__main__":
  video_path = "1.mp4"
  output_path = "output.mp4"
  hue_delta = -66

  # Generate a random output file name.
  random_name = "".join(random.choices("abcdefghijklmnopqrstuvwxyz0123456789", k=10))
  output_path = f"output_{random_name}.mp4"

  change_hue(video_path, output_path, hue_delta)
