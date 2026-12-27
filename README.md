# RoomRec

A room recognition app that predicts which room appears in a photo.

## Overview

Upload a photo or take one with your device's camera. The server processes the image with a trained model and sends back the most likely room, a confidence score, and scores for all five room labels.

The model was trained on personal videos and photos from one private house. Room and owner names were replaced with random names for privacy.

## How It Works

1. **Capture:** upload a room photo or use the camera.
2. **Predict:** the app prepares the image and runs a MobileNetV2-based classifier.
3. **Display:** the browser shows the predicted room and its confidence score.

Built with **Streamlit**, **TensorFlow/Keras**, and **MobileNetV2**. Packaged with **Docker** and previously deployed on **Google Cloud Run**.

## Demonstration

**Upload a photo or use the camera:**

![RoomRec image upload and camera options](images/app-prev1.png)

**View the predicted room and class scores:**

![RoomRec example prediction and confidence scores](images/app-prev2.png)

## Deployment Architecture

The browser sends the photo over HTTPS to Cloud Run. Inside a Docker container, the Streamlit app runs the saved model and returns the prediction.

![RoomRec browser-to-Cloud Run request and prediction flow](report/deployment_flow.png)

For data preparation, training, evaluation results, and deployment details, read the [final project report](report/final_report.md).
