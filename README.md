# Potato Leaf Disease Detection

I built this to detect whether a potato plant leaf has Early Blight, Late Blight, or is Healthy - using a CNN model with MobileNetV2 and a Django REST API to serve predictions.

Trained on the PlantVillage dataset. Got around 98% validation accuracy.

---

## What it does

You upload a potato leaf image through the web interface, and it tells you what disease it has (if any) along with a confidence score.

---

## Why I built this

Wanted to work on a real end-to-end computer vision project - not just a notebook. So I trained the model, saved it, and built an actual API around it with a simple frontend.

---

## Tech used

- Python 3.10
- TensorFlow / Keras - model training
- MobileNetV2 - transfer learning (pretrained on ImageNet)
- Django + Django REST Framework - backend API
- HTML/CSS/JS - frontend
- PlantVillage dataset - 3 classes, ~2152 images

---

## How to run it locally

**1. Clone the repo**
```bash
git clone https://github.com/RaghuBommeda/Projects.git
cd Projects
```

**2. Create and activate virtual environment**
```bash
python -m venv potato_env
potato_env\Scripts\activate
```

**3. Install dependencies**
```bash
pip install tensorflow django djangorestframework pillow django-cors-headers opencv-python
```

**4. Start the server**
```bash
cd backend
python manage.py runserver
```

**5. Open in browser**
```
http://127.0.0.1:8000/api/
```

Upload any potato leaf image and hit Detect.

---

## Model details

- Base model: MobileNetV2 (frozen, pretrained on ImageNet)
- Added: GlobalAveragePooling -> Dropout(0.3) -> Dense(3, softmax)
- Trained for 20 epochs
- Val accuracy: ~98%
- Dataset split: 80% train / 20% validation

---

## Project structure

```
potato-disease/
├── backend/
│   ├── api/          # Django app - views, urls
│   └── backend/      # Django settings, main urls
├── models/
│   └── potato_model.keras
├── training.py
└── predict.py
```

---

## Note

Model works best with images similar to the PlantVillage dataset. Random images from Google may give lower confidence or wrong results since lighting and background differ.

---

Made by Raghu Bommeda
