import os
from concurrent.futures import ThreadPoolExecutor

def rename_file(file_tuple):
    directory, filename = file_tuple
    # Split the filename and extension
    name, ext = os.path.splitext(filename)
    # Remove all dots except the last one (for the extension)
    new_name = name.replace('.', '') + ext
    # Rename the file
    os.rename(os.path.join(directory, filename), os.path.join(directory, new_name))

def rename_files(directory):
    with ThreadPoolExecutor() as executor:
        file_tuples = [(directory, filename) for filename in os.listdir(directory)]
        executor.map(rename_file, file_tuples)

# Use the specified directory
directory = os.path.expanduser('~/classifier_data/nogoal_crop')
rename_files(directory)