import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image

model = tf.keras.models.load_model("models/potato_model.keras")
CLASS_NAMES = ["Early Blight", "Late Blight", "Healthy"]

def predict(img_path):
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_array = tf.expand_dims(img_array, 0)
    predictions = model.predict(img_array)
    class_idx = np.argmax(predictions[0])
    confidence = round(100 * np.max(predictions[0]), 2)
    print(f"Prediction: {CLASS_NAMES[class_idx]} ({confidence}%)")

# TEST — pass any potato leaf image path
#"C:\potato-disease\dataset\Potato___Late_blight\0c2628d4-8d64-48a9-a157-19a9c902e304___RS_LB 4590.JPG"
predict("dataset/Potato___Late_blight/0c2628d4-8d64-48a9-a157-19a9c902e304___RS_LB 4590.JPG")