import torch
import torchvision.models as models
from torchvision import transforms
from PIL import Image
import torch
import torch.nn as nn
import torchvision.models as models
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm
# Load the pre-trained ResNet-50 model
resnet50 = models.resnet50(pretrained=False)
num_ftrs = resnet50.fc.in_features
resnet50.fc = nn.Linear(num_ftrs, 2)
# Load the saved model weights
saved_state_dict = torch.load('best_model_4.pth')
resnet50.load_state_dict(saved_state_dict)

# Move the mod the desired device
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
#device = torch.device("cpu")
resnet50 = resnet50.to(device)

# Define the transformations for the input image
transformers = transforms.Compose([
    transforms.Resize((1080, 1920)),  # Resize the images to 1920x1080
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Load the image
image = Image.open('1.png')

# Preprocess the image
image_tensor = transformers(image).unsqueeze(0).to(device)

# Set the model to evaluation mode and perform the prediction
resnet50.eval()
with torch.no_grad():
    output = resnet50(image_tensor)
    _, predicted = torch.max(output.data, 1)
    predicted_class = predicted.item()
print(predicted_class)
# # Load the class names
# with open('class_names.txt', 'r') as f:
#     class_names = [line.strip() for line in f.readlines()]

# # Get the predicted class name
# predicted_class_name = class_names[predicted_class]
# print(f'Predicted class: {predicted_class_name}')