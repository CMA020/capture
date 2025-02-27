from transformers import AutoModelForCausalLM
from PIL import Image
import torch

torch.cuda.empty_cache()

# Load the model
model = AutoModelForCausalLM.from_pretrained(
    "vikhyatk/moondream2",
    revision="2025-01-09",
    trust_remote_code=True,
    torch_dtype="auto",
    #device_map={"": "cuda"} # Uncomment this line to use GPU
)

# Load the image
image_path = "/home/cma/capture/goal_data_vccropeed/172.jpg"
image = Image.open(image_path)

# Encode the image
enc_image = model.encode_image(image)

# Query the model
response = model.query(enc_image, "Is the ball in the goal ")
print(response)
# Extract only the part before the first comma
answer = response['answer'].strip()
first_part = answer.split(',')[0]
print(first_part)