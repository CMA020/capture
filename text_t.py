def add_181_to_text_file(input_file_path, output_file_path):
  """Reads a text file, adds 181 to the contents, and writes the new contents to an output file.

  Args:
    input_file_path: The path to the input text file.
    output_file_path: The path to the output text file.
  """

  with open(input_file_path, "r") as f:
    text = f.read()

  new_text = ""
  for line in text.split("\n"):
    if line:
      file_name, file_extension = line.split(".")
      new_file_name = str(int(file_name) + 37)
      new_line = f"{new_file_name}.{file_extension}"
      new_text += new_line + "\n"

  with open(output_file_path, "w") as f:
    f.write(new_text)

if __name__ == "__main__":
  input_file_path = "train_video.txt"
  output_file_path = "output.txt"

  add_181_to_text_file(input_file_path, output_file_path)
