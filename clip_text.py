import os

def create_prompt_file(image_dir, output_file, prompt_string):
    # Get list of image files in the directory
    image_files = [f for f in os.listdir(image_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.gif', '.bmp'))]
    
    # Create the output file with the same name as the directory
    output_path = os.path.join(os.path.dirname(image_dir), output_file)
    
    # Write the prompt string for each image
    with open(output_path, 'w') as f:
        for _ in image_files:
            f.write(f"{prompt_string}\n")
    
    print(f"Created {output_path} with {len(image_files)} lines.")

# Example usage
image_directory = "/home/cma/classifier_data/nogoal_crop"
output_filename = "nogoal.txt"
prompt = "football outside footballpost"

create_prompt_file(image_directory, output_filename, prompt)