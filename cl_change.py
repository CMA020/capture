import os
import glob

def update_annotations(train_dir):
    labels_dir = os.path.join(train_dir, 'labels')
    
    # Get all annotation files
    annotation_files = glob.glob(os.path.join(labels_dir, '*.txt'))
    
    for annotation_file in annotation_files:
        with open(annotation_file, 'r') as f:
            lines = f.readlines()
        
        # Modify the lines
        modified_lines = []
        for line in lines:
            parts = line.strip().split()
            if parts and parts[0] == '1':
                parts[0] = '0'
            modified_lines.append(' '.join(parts) + '\n')
        
        # Write the modified content back to the file
        with open(annotation_file, 'w') as f:
            f.writelines(modified_lines)
        
        print(f"Updated annotations in file: {annotation_file}")

if __name__ == "__main__":
    train_directory = os.path.expanduser("~/fifa_post.v1i.yolov8/train")
    update_annotations(train_directory)