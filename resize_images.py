import os
from PIL import Image

root = "data/val"

for folder in os.listdir(root):
    path = os.path.join(root, folder)

    for img_name in os.listdir(path):
        img_path = os.path.join(path, img_name)

        try:
            img = Image.open(img_path).convert("RGB")
            img = img.resize((224,224))
            img.save(img_path)
        except:
            pass

print("Train images resized")