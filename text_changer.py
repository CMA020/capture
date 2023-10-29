input_file = "train_video.txt"  # Replace with your input file name

# Read the lines from the input file
with open(input_file, 'r') as file:
    lines = file.readlines()

# Iterate through the lines and modify them in place
for line_number, line in enumerate(lines, start=1):
    line = line.strip()
    if line.endswith(".mp4"):
        # Replace the first character with the line number
        modified_line = f"{line_number}{line[1:]}"
        lines[line_number - 1] = modified_line + "\n"

# Overwrite the input file with the modified lines
with open(input_file, 'w') as file:
    file.writelines(lines)

print("Changes made in the same file:", input_file)