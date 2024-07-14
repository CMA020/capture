import os
import glob

def process_annotation_files(source_folder1, source_folder2, target_folder):
    # Get all txt files in both source folders
    source_files1 = set(os.path.basename(f) for f in glob.glob(os.path.join(source_folder1, '*.txt')))
    source_files2 = set(os.path.basename(f) for f in glob.glob(os.path.join(source_folder2, '*.txt')))
    
    print(f"Found {len(source_files1)} files in source folder 1.")
    print(f"Found {len(source_files2)} files in source folder 2.")
    
    # Find files with the same names in both directories
    common_files = source_files1.intersection(source_files2)
    print(f"Files with the same names in both directories:")
    for file_name in common_files:
        print(file_name)
    
    # Create a set of unique filenames from both source folders
    all_filenames = source_files1.union(source_files2)
    
    for file_name in all_filenames:
        source_file_path1 = os.path.join(source_folder1, file_name)
        source_file_path2 = os.path.join(source_folder2, file_name)
        target_file_path = os.path.join(target_folder, file_name)
        
        try:
            with open(target_file_path, 'w') as target_file:
                # Process file from source folder 1 if it exists
                if os.path.exists(source_file_path1):
                    with open(source_file_path1, 'r') as source_file:
                        for line in source_file:
                            target_file.write(line.strip() + '\n')
                
                # Process file from source folder 2 if it exists
                if os.path.exists(source_file_path2):
                    with open(source_file_path2, 'r') as source_file:
                        for line in source_file:
                            target_file.write(line.strip() + '\n')
            
            print(f"Processed: {file_name}")
        except Exception as e:
            print(f"Error processing {file_name}: {str(e)}")

# Usage
source_folder1 = os.path.expanduser("~/bigB_fifa.v3i.yolov8/train/labels")
source_folder2 = os.path.expanduser("~/capture_POSTC.v1i.yolov8/train/labels")
target_folder = os.path.expanduser("~/combined_labels")  # New directory for combined files

print(f"Source folder 1: {source_folder1}")
print(f"Source folder 2: {source_folder2}")
print(f"Target folder: {target_folder}")

if not os.path.exists(source_folder1):
    print(f"Source folder 1 does not exist: {source_folder1}")
elif not os.path.exists(source_folder2):
    print(f"Source folder 2 does not exist: {source_folder2}")
else:
    # Create target folder if it doesn't exist
    os.makedirs(target_folder, exist_ok=True)
    process_annotation_files(source_folder1, source_folder2, target_folder)

print("Script execution completed.")