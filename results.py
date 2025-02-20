import os
from collections import Counter

def analyze_file(file_path):
    inside_count = 0
    outside_count = 0
    
    with open(file_path, 'r') as file:
        for line in file:
            parts = line.strip().split(',')
            if len(parts) >= 3:
                position = parts[1].strip().split()[-2]  # Get the second-to-last word
                if position == 'inside':
                    inside_count += 1
                elif position == 'outside':
                    outside_count += 1
    
    return inside_count, outside_count

def analyze_directory(directory):
    for filename in os.listdir(directory):
        if filename.endswith('.txt'):
            file_path = os.path.join(directory, filename)
            inside_count, outside_count = analyze_file(file_path)
            
            print(f"File: {filename}")
            print(f"Inside count: {inside_count}")
            print(f"Outside count: {outside_count}")
            
            if inside_count > outside_count:
                print("More occurrences: inside")
            elif outside_count > inside_count:
                print("More occurrences: outside")
            else:
                print("Equal occurrences of inside and outside")
            
            print()  # Empty line for readability

# Usage
directory_path = 'clip_results_goal'  # Replace with your directory path
analyze_directory(directory_path)