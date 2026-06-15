import json
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image


ROOT_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT_DIR / "models" / "room_model.keras"
LABELS_PATH = ROOT_DIR / "models" / "labels.json"
IMG_SIZE = (224, 224)


st.set_page_config(
    page_title="RoomRec",
    layout="centered",
    initial_sidebar_state="collapsed",
)


st.markdown(
    """
    <style>
        :root {
            --primary: #277DF5;
            --navy: #224B78;
            --ink: #15263A;
            --muted: #60758C;
            --line: #D8E5F2;
            --surface: #F4F8FC;
            --white: #FFFFFF;
        }

        .stApp {
            background:
                linear-gradient(180deg, #EDF5FF 0, #FFFFFF 340px);
            color: var(--ink);
        }

        .block-container {
            max-width: 760px;
            padding-top: 2.5rem;
            padding-bottom: 4rem;
        }

        h1, h2, h3, p, label, div {
            font-family: Inter, "Segoe UI", Arial, sans-serif;
            letter-spacing: 0;
        }

        .brand {
            display: flex;
            align-items: center;
            gap: 0.75rem;
            margin-bottom: 2.5rem;
        }

        .brand-mark {
            display: grid;
            width: 42px;
            height: 42px;
            place-items: center;
            border-radius: 8px;
            background: var(--primary);
            color: white;
            font-size: 1.25rem;
            box-shadow: 0 8px 20px rgba(39, 125, 245, 0.22);
        }

        .brand-name {
            color: var(--navy);
            font-size: 1.2rem;
            font-weight: 750;
        }

        .eyebrow {
            color: var(--primary);
            font-size: 0.78rem;
            font-weight: 750;
            text-transform: uppercase;
            margin-bottom: 0.5rem;
        }

        .intro h1 {
            color: var(--navy);
            font-size: 2.35rem;
            line-height: 1.12;
            margin: 0;
        }

        .intro p {
            max-width: 610px;
            margin: 0.85rem 0 2rem;
            color: var(--muted);
            font-size: 1rem;
            line-height: 1.65;
        }

        .section-label {
            color: var(--navy);
            font-size: 0.95rem;
            font-weight: 700;
            margin: 0.35rem 0 0.65rem;
        }

        div[data-testid="stRadio"] > label {
            display: none;
        }

        div[data-testid="stRadio"] [role="radiogroup"] {
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 0.65rem;
            padding: 0.35rem;
            border: 1px solid var(--line);
            border-radius: 8px;
            background: #EAF2FA;
        }

        div[data-testid="stRadio"] [role="radiogroup"] label {
            justify-content: center;
            min-height: 44px;
            margin: 0;
            padding: 0.65rem 1rem;
            border-radius: 6px;
            background: transparent;
            color: #000000 !important;
            font-weight: 650;
            cursor: pointer;
        }

        div[data-testid="stRadio"] [role="radiogroup"] label p,
        div[data-testid="stRadio"] [role="radiogroup"] label span {
            color: #000000 !important;
            opacity: 1 !important;
        }

        div[data-testid="stRadio"] [role="radiogroup"] label:has(input:checked) {
            background: var(--white);
            color: #000000 !important;
            box-shadow: 0 2px 8px rgba(34, 75, 120, 0.12);
        }

        div[data-testid="stFileUploader"],
        div[data-testid="stCameraInput"] {
            margin-top: 0.8rem;
        }

        div[data-testid="stFileUploaderDropzone"],
        div[data-testid="stCameraInput"] > div {
            border-color: #AFC9E4;
            border-radius: 8px;
            background: var(--surface);
        }

        .result-header {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 1rem;
            margin: 2rem 0 0.8rem;
            padding-top: 1.5rem;
            border-top: 1px solid var(--line);
        }

        .result-room {
            color: var(--navy);
            font-size: 1.55rem;
            font-weight: 780;
        }

        .confidence {
            flex: 0 0 auto;
            padding: 0.45rem 0.65rem;
            border-radius: 6px;
            background: #E8F2FF;
            color: var(--primary);
            font-weight: 750;
        }

        .probability-title {
            margin: 1.5rem 0 0.5rem;
            color: var(--navy);
            font-size: 1rem;
            font-weight: 700;
        }

        div[data-testid="stProgress"] > div > div > div {
            background-color: var(--primary);
        }

        div[data-testid="stImage"] img {
            border: 1px solid var(--line);
            border-radius: 8px;
        }

        @media (max-width: 640px) {
            .block-container {
                padding: 1.25rem 1rem 3rem;
            }

            .brand {
                margin-bottom: 2rem;
            }

            .intro h1 {
                font-size: 1.85rem;
            }

            .result-header {
                align-items: flex-start;
                flex-direction: column;
            }
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model_and_labels():
    model = tf.keras.models.load_model(MODEL_PATH)
    with LABELS_PATH.open("r", encoding="utf-8") as file:
        labels = json.load(file)
    return model, labels


def preprocess_image(image):
    image = image.convert("RGB")
    image = image.resize(IMG_SIZE)
    image_array = np.asarray(image)
    return np.expand_dims(image_array, axis=0)


def predict_room(model, labels, image):
    predictions = model.predict(preprocess_image(image), verbose=0)[0]
    predicted_index = int(np.argmax(predictions))
    return labels[predicted_index], float(predictions[predicted_index]), predictions


st.markdown(
    """
    <div class="brand">
        <div class="brand-mark">⌂</div>
        <div class="brand-name">RoomRec</div>
    </div>
    <div class="intro">
        <div class="eyebrow">AI room recognition</div>
        <h1>Identify a room from one photo</h1>
        <p>Upload an existing image or take a new photo. RoomRec will analyze it and show the most likely room with a confidence score.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="section-label">Choose an image source</div>', unsafe_allow_html=True)
input_method = st.radio(
    "Choose an image source",
    ("Upload photo", "Use camera"),
    horizontal=True,
    label_visibility="collapsed",
)

if input_method == "Upload photo":
    image_file = st.file_uploader(
        "Upload a room photo",
        type=["jpg", "jpeg", "png", "webp"],
        help="Choose a clear JPG, PNG, or WebP image.",
    )
else:
    image_file = st.camera_input("Take a picture of the room")

if image_file is not None:
    image = Image.open(image_file)
    st.image(image, caption="Selected room photo", use_container_width=True)

    try:
        model, labels = load_model_and_labels()
        predicted_label, confidence, probabilities = predict_room(model, labels, image)
    except (OSError, ValueError, tf.errors.OpError) as error:
        st.error(f"The prediction pipeline could not run: {error}")
        st.stop()

    st.markdown(
        f"""
        <div class="result-header">
            <div>
                <div class="eyebrow">Prediction</div>
                <div class="result-room">{predicted_label}</div>
            </div>
            <div class="confidence">{confidence:.1%} confidence</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="probability-title">Class probabilities</div>', unsafe_allow_html=True)
    ranked_results = sorted(
        zip(labels, probabilities),
        key=lambda item: item[1],
        reverse=True,
    )
    for label, probability in ranked_results:
        left, right = st.columns([4, 1])
        left.write(label)
        right.markdown(f"**{probability:.1%}**")
        st.progress(float(probability))
