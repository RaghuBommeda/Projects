from django.shortcuts import render

# Create your views here.
import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image
from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework import status
from PIL import Image
import io

# Load model once when server starts
MODEL_PATH = r"C:/potato-disease/models/potato_model.keras"
model = tf.keras.models.load_model(MODEL_PATH)
CLASS_NAMES = ["Early Blight", "Late Blight", "Healthy"]

class PredictView(APIView):
    def post(self, request):
        if 'image' not in request.FILES:
            return Response({"error": "No image provided"}, status=status.HTTP_400_BAD_REQUEST)

        img_file = request.FILES['image']
        img = Image.open(io.BytesIO(img_file.read())).resize((224, 224))
        img_array = tf.keras.preprocessing.image.img_to_array(img)
        img_array = tf.expand_dims(img_array, 0)

        predictions = model.predict(img_array)
        class_idx = np.argmax(predictions[0])
        confidence = round(float(np.max(predictions[0])) * 100, 2)

        return Response({
            "class": CLASS_NAMES[class_idx],
            "confidence": f"{confidence}%"
        })
def home(request):
    return render(request, 'api/index.html')