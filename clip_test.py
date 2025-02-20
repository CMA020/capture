from PIL import Image
from transformers import CLIPProcessor, CLIPModel

# Load the CLIP model and processor
model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

# Load a local image
image_path = "/home/cma/capture/goal_data_vccropeed/172.jpg"  # Replace with the path to your local image
image = Image.open(image_path)

# Define the classes we want to check
classes = ["ball inside footballpost ", "ball outside net "]

# Process the image and text
inputs = processor(text=classes, images=image, return_tensors="pt", padding=True)

# Get the model outputs
outputs = model(**inputs)

# Calculate the image-text similarity scores
logits_per_image = outputs.logits_per_image

# Calculate the probabilities using softmax
probs = logits_per_image.softmax(dim=1)

# Print the results
for i, class_name in enumerate(classes):
    print(f"Probability of '{class_name}': {probs[0][i].item():.4f}")