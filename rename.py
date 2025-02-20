import os

def rename_files(directory):
    # Get all files in the directory
    files = [f for f in os.listdir(directory) if os.path.isfile(os.path.join(directory, f))]
    
    # Sort the files to ensure consistent ordering
    files.sort()
    
    # Rename files
    for i, filename in enumerate(files, start=1):
        # Get the file extension
        _, ext = os.path.splitext(filename)
        
        # Create the new filename
        new_filename = f"{i}.jpg"
        
        # Full paths for old and new filenames
        old_file = os.path.join(directory, filename)
        new_file = os.path.join(directory, new_filename)
        
        # Rename the file
        os.rename(old_file, new_file)
        print(f"Renamed: {filename} -> {new_filename}")

# Specify the directory path
directory =os.path.expanduser("~/classifier_data/nogoal_crop")

# Call the function
rename_files(directory)