import cv2
import os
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
  # Get the path to the folder containing the video files.
  video_folder_path = os.path.expanduser("~/train")

  # Get a list of all the video files in the folder.
  video_files = os.listdir(video_folder_path)

  # Iterate over the video files and change the hue values of each file.
  for video_file in video_files:
    video_path = os.path.join(video_folder_path, video_file)

    # Get the file name and file extension of the video file.
    file_name, file_extension = os.path.splitext(video_file)

    # Check if the video file has a file extension.
    if file_extension:
      # Generate a new output file name.
      output_file_name = str(int(file_name) + 37) + file_extension
      output_path = os.path.join(os.path.expanduser("~/train_conv"), output_file_name)

      change_hue(video_path, output_path, 126)
    else:
      print("Skipping video file", video_file, "because it does not have a file extension.")
