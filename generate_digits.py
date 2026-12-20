import os
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import cv2
import random

fonts_folder = "C:/Windows/Fonts"  # Path to system fonts (update if needed)
font_files = [os.path.join(fonts_folder, f) for f in os.listdir(fonts_folder) if f.endswith('.ttf')]
output_folder = "realistic_digits"
os.makedirs(output_folder, exist_ok=True)

digits = list(range(10))
num_per_digit = 500  # Change to how many samples you want per digit

def random_color():
    return tuple(np.random.randint(0, 255, 3).tolist())

for digit in digits:
    for i in range(num_per_digit):
        img = Image.new('RGB', (64, 64), color=random_color())
        d = ImageDraw.Draw(img)
        font_path = random.choice(font_files)
        font_size = random.randint(32, 58)
        font = ImageFont.truetype(font_path, font_size)
        text_color = random_color()
        x = random.randint(0, 30)
        y = random.randint(0, 30)
        d.text((x, y), str(digit), fill=text_color, font=font)
        # Add random noise
        cv_img = np.array(img)
        noise = np.random.randint(0, 50, (64, 64, 3), dtype='uint8')
        noisy_img = cv2.addWeighted(cv_img, 0.9, noise, 0.1, 0)
        out = Image.fromarray(noisy_img)
        out.save(f"{output_folder}/{digit}_{i}.png")
print("Dataset generated in", output_folder)