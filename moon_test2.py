import moondream as md
from PIL import Image

# Initialize with local model path. Can also read .mf.gz files, but we recommend decompressing
# up-front to avoid decompression overhead every time the model is initialized.
model = md.vl(model="/home/cma/Downloads/moondream_goal_detection.safetensors")

# Load and process image
image = Image.open("/home/cma/capture/t3.png")
encoded_image = model.encode_image(image)

# Generate caption
# caption = model.caption(encoded_image)["caption"]
# print("Caption:", caption)

# Ask questions
answer = model.query(encoded_image, "What's in this image?")["answer"]
print("Answer:", answer)