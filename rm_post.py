import os
import glob

def process_annotations(train_dir):
    images_dir = os.path.join(train_dir, 'images')
    labels_dir = os.path.join(train_dir, 'labels')
    
    # Get all annotation files
    annotation_files = glob.glob(os.path.join(labels_dir, '*.txt'))
    
    for annotation_file in annotation_files:
        with open(annotation_file, 'r') as f:
            lines = f.readlines()
        
        # Filter lines that start with 0 or 1
        valid_lines = [line for line in lines if line.strip().startswith(('0', '1'))]
        
        # Remove lines starting with 0
        new_lines = [line for line in valid_lines if not line.strip().startswith('1')]
        
        # Check if class 1 is present in any line
        class_1_present = any(line.strip().startswith('0') for line in new_lines)
        
        if not class_1_present:
            # Delete the annotation file
            os.remove(annotation_file)
            print(f"Deleted annotation file: {annotation_file}")
            
            # Delete the corresponding image file
            image_name = os.path.splitext(os.path.basename(annotation_file))[0]
            image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
            
            for ext in image_extensions:
                image_path = os.path.join(images_dir, image_name + ext)
                if os.path.exists(image_path):
                    os.remove(image_path)
                    print(f"Deleted image file: {image_path}")
                    break
        else:
            # Write the new lines back to the file
            with open(annotation_file, 'w') as f:
                f.writelines(new_lines)
            print(f"Updated annotation file: {annotation_file}")

if __name__ == "__main__":
    train_directory = os.path.expanduser("/home/cma/Downloads/capture_yolo.v7i.yolov7pytorch/train")
    process_annotations(train_directory)