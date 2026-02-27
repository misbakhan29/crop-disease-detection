from gradcam import make_gradcam_heatmap, overlay_heatmap
import cv2
import tensorflow as tf
from PIL import Image
import numpy as np

model = tf.keras.models.load_model("plant_disease_model.keras")

class_names = [
    "Pepper_Bacterial_spot",
    "Pepper_Healthy",
    "Potato_Early_blight",
    "Potato_Late_blight",
    "Tomato_Early_blight",
    "Tomato_Late_blight",
    "Tomato_Healthy"
]

img = Image.open("test.jpeg").convert("RGB")
img = img.resize((224,224))
img = Image.open("test.jpeg").convert("RGB")
img = img.resize((224,224))

arr = np.array(img) / 255.0
arr = np.expand_dims(arr, axis=0)

pred = model.predict(arr)
img = np.array(img)/255.0
img = np.expand_dims(img,0)
pred = model.predict(img)
print("Prediction:", class_names[np.argmax(pred)])
last_conv = "Conv_1"

heatmap = make_gradcam_heatmap(arr, model, last_conv)

orig = np.array(img)

cam_img = overlay_heatmap(heatmap, orig)

cv2.imwrite("heatmap.jpg", cv2.cvtColor(cam_img, cv2.COLOR_RGB2BGR))
print("Heatmap saved as heatmap.jpeg")