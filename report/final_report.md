# RoomRec: Final Project Report


## 1. What the application does

RoomRec app recognizes a room from a photograph. A user uploads an image or takes a picture with their device camera, and the application displays the most likely room.

The project uses personal videos and photographs from one private house. Room and owner names were replaced with random names for privacy. The five labels are `AzizaRoom`, `BibaRoom`, `LivingRoom`, `MaramRoom`, and `MustaphaRoom`.

The goal is to recognize a familiar room from different viewing angles and associate it with its family member's anonymous label.

## 2. Data and preparation

Current files on disk:

| Room label | Training videos | Validation videos | Training images | Validation images | Test photos |
| --- | ---: | ---: | ---: | ---: | ---: |
| AzizaRoom | 5 | 1 | 142 | 36 | 1 |
| BibaRoom | 5 | 1 | 162 | 33 | 1 |
| LivingRoom | 5 | 1 | 160 | 36 | 1 |
| MaramRoom | 5 | 1 | 165 | 34 | 1 |
| MustaphaRoom | 5 | 1 | 160 | 37 | 2 |
| **Total** | **25** | **5** | **789** | **176** | **6** |

- **Training:** images the model learns from.
- **Validation:** separate images used to monitor learning and choose the best checkpoint.
- **Testing:** additional photos used to check predictions after training.

Preparation follows these steps:

1. Put videos in `data/raw_videos/train/<room>/` or `data/raw_videos/validation/<room>/`.
2. `src/extract_frames.py` uses OpenCV to extract approximately **one frame per second**, according to its current setting. Frames are saved as JPG files.
3. Training resizes images to **224 x 224 pixels**. Prediction converts uploaded photos to RGB and resizes them to the same dimensions.
4. During training, random horizontal flips, small rotations, zoom, contrast, and brightness changes provide extra variation.
5. Model used : MobileNetV2 

Data Distribution :

![Saved training and validation data distribution](../Visualizations/DataDistribution2.png)

## 3. Model and training

The model uses **transfer learning**: reuse a network that already learned general image features, then teach a small final classifier the five rooms.

```text
224 x 224 RGB image
  -> training-only augmentation
  -> MobileNetV2 preprocessing
  -> pretrained MobileNetV2 feature extractor (frozen)
  -> global average pooling
  -> dropout (30%)
  -> five-class softmax classifier
```

Settings in `src/train.py`:

| Setting | Value |
| --- | --- |
| Maximum epochs (passes through the training set) | 17 |
| Batch size (images processed together) | 32 |
| Optimizer / learning rate | Adam / 0.0001 |
| Loss (training error measure) | Sparse categorical cross-entropy |
| Checkpoint selection | Highest validation accuracy |
| Early stopping | Stop after 4 epochs without validation-accuracy improvement; restore best weights |

## 4. Results 

### Training and validation

![Saved model accuracy and loss curves](../Visualizations/ModelPerformance.png)

The saved graph shows 17 epochs (numbered 0 to 16). Approximate final values read from the graph are:

| Measure | Training | Validation |
| --- | ---: | ---: |
| Accuracy | 83% | 47% |
| Loss | 0.60 | 1.23 |



### Saved test result

`src/evaluate.py` compares predictions with the room-folder names in `data/test/`, prints a classification report, and displays a confusion matrix. Rows are the actual room; columns are the prediction. Diagonal entries are correct predictions.

![Saved six-photo confusion matrix](../Visualizations/Heatmap2.png)

The saved matrix contains **5 correct predictions out of 6 photos: 83.3% accuracy**. AzizaRoom, BibaRoom, LivingRoom, and MaramRoom each have one correct prediction. One of two MustaphaRoom photos is correct; the other is predicted as MaramRoom.


## 5. Docker and Google Cloud deployment

![RoomRec deployment and photo prediction flow](deployment_flow.png)


### What happens when a user sends a photo

1. The user opens the application in a browser and uploads a photo or grants access to their **own device's camera**.
2. The photo travels to the Cloud Run service over HTTPS.
3. Cloud Run forwards the request to the Streamlit application listening on port 8080 inside its container.
4. The app loads and caches the saved model and labels, then converts the image to RGB, resizes it, and prepares a one-image batch.
5. The existing model runs **inference** (prediction, not retraining) on the CPU and returns five scores.
6. Streamlit displays the highest-scoring room, confidence, and all class scores in the browser.

There is no database or explicit uploaded-photo saving routine in the current app. This is not a complete privacy or infrastructure-retention audit. Public access was suitable for an accessible demonstration, but a private household application should review access controls before wider use.
