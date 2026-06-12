import json 
import numpy as np 
import tensorflow as tf 
from PIL import Image 

MODEL_PATH = "models/room_model.keras"
LABELS_PATH = "models/labels.json" 
IMG_SIZE = (224 ,224)

model = tf.keras.models.load_model(MODEL_PATH)

with open(LABELS_PATH ,"r") as f: 
    labels = json.load(f)

def predict_image(image_path):
    image = Image.open(image_path).convert("RGB")
    image = image.resize(IMG_SIZE)

    image_array = np.array(image)
    image_array = np.expand_dims(image_array ,axis=0)

    predictions = model.predict(image_array)
    predicted_index = int(np.argmax(predictions[0]))
    confidence = float(np.max(predictions[0]))

    return labels[predicted_index] ,confidence

if __name__ == "__main__":
    image_path = "/home/ch/projects/roomRecognation-app/data/test/test.jpeg"
    label ,confidence = predict_image(image_path)
    print(f"Prediction: {label} ")
    print(f"confidence: {confidence:.2f} ")
