import cv2
from ultralytics import YOLO
import os
import glob
import torch
import torchvision.models as models
from torchvision import transforms
from PIL import Image
import torch.nn as nn
import time
# Load the YOLOv8 model
yolo_model = YOLO("/home/cma/capture/best_P_800_2.pt")

# Load the pre-trained ResNet-50 model
resnet50 = models.resnet50(pretrained=False)
num_ftrs = resnet50.fc.in_features
resnet50.fc = nn.Linear(num_ftrs, 2)

# Load the saved model weights
saved_state_dict = torch.load('/home/cma/capture/best_model_goal_3.pth')
resnet50.load_state_dict(saved_state_dict)

# Move the model to the desired device
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
resnet50 = resnet50.to(device)

# Define the transformations for the input image
transformers = transforms.Compose([
    transforms.Resize((600, 700)),  # Resize the images to 1920x1080
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def process_image(img_path, output_dir):
    # Load the image
    img = cv2.imread(img_path)
    height, width, _ = img.shape

    # Run YOLOv8 inference
    results = yolo_model.predict(img, stream=True, conf=0.6)
    pil_img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

            # Preprocess the image for ResNet
    image_tensor = transformers(pil_img).unsqueeze(0).to(device)
    # Iterate through the detected objects
    for idx, result in enumerate(results):
        
        boxes = result.boxes
        print(boxes)
        for box in boxes:
            cls=int(box.cls[0])

            x1 = int(box.xyxy[0][0])
            y1 = int(box.xyxy[0][1])
            x2 = int(box.xyxy[0][2])
            y2 = int(box.xyxy[0][3])
            h = y2 - y1
            w = x2 - x1
            x1 = max(0, int(x1 - (w*0.7)))
            y1 = max(0, int(y1 - (h*0.4)))
            x2 = min(width, int(x2 + (w*0.7)))
            y2 = min(height, int(y2 + (h*0.4)))

            # Crop the image within the modified bounding box
            cropped_img = img[y1:y2, x1:x2]

            # Convert cropped image to PIL Image
            pil_img = Image.fromarray(cv2.cvtColor(cropped_img, cv2.COLOR_BGR2RGB))

            # Preprocess the image for ResNet
            image_tensor = transformers(pil_img).unsqueeze(0).to(device)
            cv2.imshow("sad",cropped_img)
            cv2.waitKey(1000)   
            resnet50.eval()

            with torch.no_grad():
                output = resnet50(image_tensor)
                _, predicted = torch.max(output.data, 1)
                predicted_class = predicted.item()

            print(predicted_class, img_path )     

   # Set the model to evaluation mode and perform the prediction
    

def main():
    input_dir = os.path.expanduser("/home/cma/capture/nogoal2")
    output_dir = os.path.expanduser("~/classifier_data/goal_crop")

    # Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)

    # Get all image files in the input directory
    image_files = glob.glob(os.path.join(input_dir, "*.jpg")) + glob.glob(os.path.join(input_dir, "*.png"))

    # Process images
    for img_path in image_files:
        process_image(img_path, output_dir)

if __name__ == "__main__":
    main()