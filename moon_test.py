from transformers import AutoModelForCausalLM
from PIL import Image

model = AutoModelForCausalLM.from_pretrained(
    "vikhyatk/moondream2",
    revision="2025-01-09",
    trust_remote_code=True,
    # Uncomment to run on GPU.
    device_map={"": "cuda"}
)

image = Image.open('/home/cma/capture/no_goal_data_cropped/148.jpg')
enc_image = model.encode_image(image)
print(model.query(enc_image, "Is the ball in the goal "))
# Visual Querying
# print("\nVisual query: 'How many people are in the image?'")
# print(model.query(image, "How many people are in the image?")["answer"])
