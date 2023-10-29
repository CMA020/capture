import cv2
import numpy as np
import tkinter as tk
from tkinter import Scale
from PIL import Image, ImageTk

# Function to update the contrast and display the image
def update_contrast(contrast_value):
    # Update the contrast
    contrast = contrast_value / 100.0
    adjusted_image = cv2.convertScaleAbs(original_image, alpha=contrast, beta=0)

    # Display the adjusted image
    updated_photo = ImageTk.PhotoImage(image=Image.fromarray(adjusted_image))
    label.config(image=updated_photo)
    label.image = updated_photo

# Load the image
image_path = 'Sample1.jpg'
original_image = cv2.imread(image_path)

# Resize the image to 600x400
original_image = cv2.resize(original_image, (600, 400))

# Create the main window
window = tk.Tk()
window.title("Image Contrast Adjuster")

# Create a label to display the image
label = tk.Label(window)
label.pack()

# Display the original image
original_photo = ImageTk.PhotoImage(image=Image.fromarray(original_image))
label.config(image=original_photo)
label.image = original_photo

# Create a slider to adjust contrast
contrast_scale = Scale(window, from_=1, to=200, orient='horizontal', label='Contrast')
contrast_scale.set(100)  # Set the default contrast value
contrast_scale.pack()

# Attach the update_contrast function to the slider
contrast_scale.bind("<Motion>", lambda event, s=contrast_scale: update_contrast(s.get()))

# Start the main loop
window.mainloop()