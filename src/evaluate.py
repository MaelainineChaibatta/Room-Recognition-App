import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sb
import tensorflow as tf
from PIL import Image
from sklearn.metrics import classification_report  ,confusion_matrix 
from predict import  MODEL_PATH ,IMG_SIZE ,LABELS_PATH
from train import ROOT_DIR


TEST_DIR = ROOT_DIR / "data" / "test"

def preprocess_image(image_path):
    image = Image.open(image_path).convert("RGB")
    image = image.resize(IMG_SIZE)
    image_array = np.array(image)
    return np.expand_dims(image_array, axis=0)

def load_model_and_labels():
    model = tf.keras.models.load_model(MODEL_PATH)
    with open(LABELS_PATH ,"r", encoding="utf-8") as file:
        labels = json.load(file)
    return model, labels

def test():
    model ,labels = load_model_and_labels()
    true_labels = list()
    predicted_labels = list()

    for class_dir in TEST_DIR.iterdir():
        if not class_dir.is_dir():
            continue
        
        true_label = class_dir.name

        for image_path in class_dir.glob("*.*"):
            image_array = preprocess_image(image_path)

            predictions = model.predict(image_array ,verbose=0)
            predicted_index = int(np.argmax(predictions[0]))
            predicted_label = labels[predicted_index]

            true_labels.append(true_label)
            predicted_labels.append(predicted_label)
    
    print("Classification Repport : ")
    print(classification_report(true_labels ,predicted_labels ,labels=labels))

    matrix = confusion_matrix(true_labels ,predicted_labels ,labels=labels)

    sb.set_theme(style="darkgrid")
    plt.figure(figsize=(12 ,8))
    axis = sb.heatmap(
        matrix ,
        annot=True ,
        fmt="d" ,
        cmap="Purples" ,
        xticklabels=labels ,
        yticklabels=labels ,
    )

    axis.set_facecolor("#E5E7EB")
    plt.gcf().set_facecolor("#D1D5DB")
    
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted Room")
    plt.ylabel("True Room")

    plt.tight_layout()
    plt.show()

if __name__== "__main__":
    test()