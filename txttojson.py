import json

def process_file(input_file, output_file):
    data = {}
    
    with open(input_file, 'r') as f:
        lines = f.readlines()
    
    for line in lines:
        parts = line.strip().split('  ')
        if len(parts) == 2:
            image_name, description = parts
            
            labels = [description]
            if description == "football inside footballpost":
                labels.append("goal")
            elif description == "football outside footballpost":
                labels.append("not a goal")
            
            data[image_name] = labels
    
    with open(output_file, 'w') as f:
        json.dump(data, f, indent=4)

# Usage
input_file = '/home/cma/classifier_data/data.txt'  # Replace with your input file name
output_file = 'capture_tune.json'  # Replace with your desired output file name

process_file(input_file, output_file)
print(f"JSON file has been created: {output_file}")