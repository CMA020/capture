import cv2
import os

# Define the folder containing your video files and the output video file name
folder_path = os.path.expanduser("~/buffer")
output_file = 'output_video.mp4'

# Get a list of video files in the folder
video_files = [f for f in os.listdir(folder_path) if f.endswith('.mkv')]

# Initialize the video writer
fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # Codec for the output video (you can change it if needed)
frame_rate = 30  # Adjust this as per your requirements

# Get the first video's resolution
first_video = cv2.VideoCapture(os.path.join(folder_path, video_files[0]))
# width = int(first_video.get(3))
# height = int(first_video.get(4))

width = 1920
height = 1080


out = cv2.VideoWriter(os.path.join(folder_path, output_file), fourcc, frame_rate, (width, height))

# Iterate through each video file, read frames, and write them to the output video
for video_file in video_files:
    video = cv2.VideoCapture(os.path.join(folder_path, video_file))

    while True:
        ret, frame = video.read()
        #cv2.imshow("awd",frame)
        cv2.waitKey(1)
        if not ret:
            break

        out.write(frame)

    video.release()

out.release()
cv2.destroyAllWindows()
