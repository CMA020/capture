import os

folder_path = os.path.expanduser("~/vids")  # Replace with the path to your folder

if os.path.exists(folder_path) and os.path.isdir(folder_path):
    for filename in os.listdir(folder_path):
        old_name = os.path.join(folder_path, filename)
        if os.path.isfile(old_name):
            file_name, file_extension = os.path.splitext(filename)
            try:
                new_number = int(file_name) + 454
                new_name = os.path.join(folder_path, str(new_number) + file_extension)
                os.rename(old_name, new_name)
                print(f'Renamed: {old_name} to {new_name}')
            except ValueError:
                print(f'Skipped: {old_name} (Not a numbered file)')
else:
    print(f"The folder '{folder_path}' does not exist or is not a directory.")