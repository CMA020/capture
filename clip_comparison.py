import os
from PIL import Image
from transformers import CLIPProcessor, CLIPModel
import torch
import concurrent.futures
import multiprocessing

def process_image(image_path, classes, model, processor, device):
    image = Image.open(image_path)
    inputs = processor(text=classes, images=image, return_tensors="pt", padding=True)
    
    # Move inputs to the GPU
    inputs = {key: value.to(device) for key, value in inputs.items()}
    
    with torch.no_grad():
        outputs = model(**inputs)
    
    logits_per_image = outputs.logits_per_image
    probs = logits_per_image.softmax(dim=1)
    
    max_prob, max_class_idx = torch.max(probs, dim=1)
    predicted_class = classes[max_class_idx.item()]
    
    return image_path, predicted_class, max_prob.item()

def main():
    # Check if CUDA is available and use GPU if possible
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load the CLIP model and processor
    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

    # Define the variable for the object being classified
    x = "footballpost"  # Change this to classify for different objects, e.g., "goal", "hoop", etc.

    # Define the directory containing the images
    image_dir = "/home/cma/classifier_data/goal_crop2"

    # Define the directory for storing classification results
    results_dir = "clip_results_goal"
    os.makedirs(results_dir, exist_ok=True)

    # Define the output file path using the variable x
    output_file = os.path.join(results_dir, f"classification_results_{x}.txt")

    # Define the classes we want to check, using the variable x
    classes = [f"football inside {x}", f"football outside {x}"]

    # Get list of image files
    image_files = [os.path.join(image_dir, f) for f in os.listdir(image_dir)
                   if f.lower().endswith(('.png', '.jpg', '.jpeg', '.gif', '.bmp'))]

    # Get the number of CPU cores
    max_workers = multiprocessing.cpu_count()

    # Process images using ThreadPoolExecutor
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_image = {executor.submit(process_image, image_path, classes, model, processor, device): image_path
                           for image_path in image_files}
        
        with open(output_file, 'w') as f:
            for future in concurrent.futures.as_completed(future_to_image):
                image_path = future_to_image[future]
                try:
                    image_path, predicted_class, max_prob = future.result()
                    image_name = os.path.basename(image_path)
                    f.write(f"{image_name},{predicted_class},{max_prob:.4f}\n")
                except Exception as exc:
                    print(f'{image_path} generated an exception: {exc}')

    print(f"Classification results have been written to {output_file}")

if __name__ == "__main__":
    main()
