import cv2
import torch
from super_image import EdsrModel, ImageLoader
from PIL import Image
import numpy as np

# Load the pre-trained EDSR model
model = EdsrModel.from_pretrained('eugenesiow/edsr-base', scale=4)

# Input and output video paths
input_video_path = '/home/cma/capture/2.mp4'
output_video_path = '4k_video.mp4'

# Open the input video
cap = cv2.VideoCapture(input_video_path)

# Get video properties
fps = cap.get(cv2.CAP_PROP_FPS)
frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

# Read the first frame to get dimensions
ret, frame = cap.read()
if not ret:
    print("Failed to read the video")
    exit()

# Calculate 4K dimensions
aspect_ratio = frame.shape[1] / frame.shape[0]
if aspect_ratio > 16/9:
    new_width = 3840
    new_height = int(3840 / aspect_ratio)
else:
    new_height = 2160
    new_width = int(2160 * aspect_ratio)

# Create VideoWriter object
fourcc = cv2.VideoWriter_fourcc(*'XVID')
out = cv2.VideoWriter(output_video_path, fourcc, fps, (new_width, new_height))

# Process each frame
frame_number = 0
while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    frame_number += 1
    print(f"Processing frame {frame_number}/{frame_count}")

    # Convert frame to PIL Image
    pil_image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    # Prepare image for the model
    inputs = ImageLoader.prepare_image(pil_image)

    # Upscale the image
    with torch.no_grad():
        preds = model(inputs)

    # Convert the output tensor to a numpy array
    upscaled_frame = preds.byte().permute(0, 2, 3, 1)[0].cpu().numpy()

    # Resize to 4K
    upscaled_frame = cv2.resize(upscaled_frame, (new_width, new_height), interpolation=cv2.INTER_LANCZOS4)

    # Convert RGB to BGR for OpenCV
    upscaled_frame = cv2.cvtColor(upscaled_frame, cv2.COLOR_RGB2BGR)

    # Write the frame
    out.write(upscaled_frame)

# Release everything
cap.release()
out.release()
cv2.destroyAllWindows()

print("Video processing completed!")