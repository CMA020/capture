import os
 # Replace with the path to your input file
# Replace with the path to your output file
def read_and_update_text_file(input_file_path, output_file_path):
  """Reads a text file and updates the integer part of each line by adding 15.

  Args:
    input_file_path: The path to the input text file.
    output_file_path: The path to the output text file.
  """

  with open(input_file_path, "r") as input_file, open(output_file_path, "w") as output_file:
      for line in input_file:
          # Split the line into two parts, the first string before the space and the rest of the line.
          first_string, rest_of_line = line.split(" ", 1)

          # Check if the first string contains a period (`.`) character.
          if "." not in first_string:
              # If the first string does not contain a period (`.`) character, set the integer part to the default value of 0.
              integer_part = 0
          else:
              # Separate the `.mp4` part and the integer part of the first string.
              mp4_part, integer_part = first_string.split(".mp4")

          # Convert the integer part to an integer.
          integer_part = int(integer_part)

          # Add 15 to the integer part.
          integer_part += 15

          # Reconstruct the first string with the updated integer part.
          first_string = mp4_part + "." + str(integer_part)

          # Write the updated line to the output file.
          output_file.write(first_string + " " + rest_of_line)


if __name__ == "__main__":
    input_file_path = os.path.expanduser('~/t.txt')
    output_file_path = os.path.expanduser('~/x.txt')

    read_and_update_text_file(input_file_path, output_file_path)
