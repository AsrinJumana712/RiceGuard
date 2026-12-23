import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image, UnidentifiedImageError
from pathlib import Path
import hashlib
import io

st.set_page_config(
    page_title="Rice Leaf Disease Classification",
    page_icon="🍃",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_FILENAME = "best_rice_cnn.keras"

MODEL_CANDIDATES = [
    BASE_DIR / MODEL_FILENAME,
    BASE_DIR / "models" / MODEL_FILENAME
]

MAX_FILE_SIZE = 5 * 1024 * 1024  # 5 MB
MIN_WIDTH = 32
MIN_HEIGHT = 32

def load_css():
    css_path = BASE_DIR / "style.css"

    if css_path.exists():
        with open(css_path, "r", encoding="utf-8") as file:
            st.markdown(
                f"<style>{file.read()}</style>",
                unsafe_allow_html=True
            )
load_css()

# class names and disease informations
CLASS_NAMES = [
    "Healthy",
    "bacterial_leaf_blight",
    "brown_spot",
    "leaf_blast",
    "leaf_scald",
    "narrow_brown_spot",
    "neck_blast",
    "rice_hispa",
    "sheath_blight",
    "tungro"
]

DISEASE_INFO = {
    "Healthy": "The rice leaf appears healthy with no visible symptoms of the supported diseases.",
    "bacterial_leaf_blight": "A bacterial disease that causes yellowing, wilting and drying of rice leaves.",
    "brown_spot": "A fungal disease characterized by brown spots on rice leaves.",
    "leaf_blast": "A fungal disease that produces characteristic lesions on rice leaves.",
    "leaf_scald": "A disease causing scald-like lesions on rice leaves.",
    "narrow_brown_spot": "A disease characterized by narrow brown lesions on rice leaves.",
    "neck_blast": "Rice blast symptoms affecting the neck region of the rice panicle.",
    "rice_hispa": "Damage associated with rice hispa beetle feeding on rice leaves.",
    "sheath_blight": "A fungal disease that affects the leaf sheath.",
    "tungro": "A viral disease that can cause yellow-orange discoloration and stunted growth."
}

# load CNN model
@st.cache_resource
def load_cnn_model(model_path):
    loaded_model = tf.keras.models.load_model(
        model_path,
        compile=False
    )

    if loaded_model.output_shape[-1] != len(CLASS_NAMES):
        raise ValueError("The model does not have 10 output classes.")

    return loaded_model

MODEL_PATH = next(
    (path for path in MODEL_CANDIDATES if path.is_file()),
    None
)

model = None
MODEL_LOADED = False
MODEL_ERROR = None

if MODEL_PATH:
    try:
        model = load_cnn_model(str(MODEL_PATH))
        MODEL_LOADED = True
    except Exception as e:
        MODEL_ERROR = str(e)
else:
    MODEL_ERROR = "Model file not found."

# image preprocessing
def preprocess_image(image):
    image_height = model.input_shape[1]
    image_width = model.input_shape[2]

    # Convert image to RGB
    image = image.convert("RGB")

    # Convert PIL image to TensorFlow tensor
    image_array = np.asarray(image, dtype=np.uint8)
    image_tensor = tf.convert_to_tensor(image_array)

    # Resize while preserving aspect ratio
    image_tensor = tf.image.resize_with_pad(
        image_tensor,
        image_height,
        image_width
    )

    # Normalize pixel values
    image_tensor = tf.cast(image_tensor, tf.float32) / 255.0

    # Add batch dimension
    image_tensor = tf.expand_dims(image_tensor, axis=0)

    return image_tensor

# disease prediction
def predict_disease(image):
    processed_image = preprocess_image(image)

    predictions = model.predict(processed_image, verbose=0)

    probabilities = predictions[0]
    predicted_index = int(np.argmax(probabilities))
    predicted_class = CLASS_NAMES[predicted_index]
    confidence = float(probabilities[predicted_index] * 100)

    return predicted_class, confidence, probabilities

st.markdown(
    '<div class="main-title">🍃 Rice Leaf Disease Classification</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">AI-Based Rice Leaf Disease Detection System using CNN</div>',
    unsafe_allow_html=True
)

if MODEL_LOADED:
    st.success("CNN model loaded successfully!")
else:
    st.error(f"Unable to load CNN model: {MODEL_ERROR}")

st.divider()

# image upload and validation
st.markdown(
    '<div class="section-title">Rice Leaf Disease Detection</div>',
    unsafe_allow_html=True
)

st.write("Upload a rice leaf image in JPG, JPEG or PNG format.")

uploaded_file = st.file_uploader(
    "Choose a rice leaf image",
    type=["jpg", "jpeg", "png"],
    key="rice_leaf_upload"
)

# Clear previous prediction
if st.button("🔄 Clear Prediction"):
    st.session_state.pop("prediction", None)
    st.rerun()

if uploaded_file is not None:

    image_bytes = uploaded_file.getvalue()
    image_id = hashlib.md5(image_bytes).hexdigest()

    # File size validation
    if uploaded_file.size > MAX_FILE_SIZE:
        st.error("Image size must be less than 5 MB.")
        st.session_state.pop("prediction", None)
        st.stop()

    try:
        # Verify that the uploaded file is a valid image
        check_image = Image.open(io.BytesIO(image_bytes))
        check_image.verify()

        # Reopen image after verification
        image = Image.open(io.BytesIO(image_bytes))

        # Image dimension validation
        if image.width < MIN_WIDTH or image.height < MIN_HEIGHT:
            st.error(
                "Image resolution is too small. "
                "Please upload an image at least 32 × 32 pixels."
            )
            st.session_state.pop("prediction", None)
            st.stop()

        image = image.convert("RGB")

        col1, col2 = st.columns(2, gap="large")

        with col1:
            st.subheader("Uploaded Image")
            st.image( image,
                caption="Input Rice Leaf Image",
                use_column_width=True
            )

        with col2:
            st.subheader("Classification")
            st.write("Click below to analyze the uploaded image.")

            predict_button = st.button( "Predict Disease",
                type="primary",
                use_container_width=True,
                disabled=not MODEL_LOADED
            )

            if predict_button:
                with st.spinner("Analyzing rice leaf image..."):
                    predicted_class, confidence, probabilities = (
                        predict_disease(image)
                    )

                    st.session_state.prediction = {
                        "image_id": image_id,
                        "predicted_class": predicted_class,
                        "confidence": confidence,
                        "probabilities": probabilities
                    }

        # Display prediction for the current image only
        result = st.session_state.get("prediction")

        if result and result["image_id"] == image_id:

            st.divider()

            st.markdown(
                '<div class="section-title">Prediction Results</div>',
                unsafe_allow_html=True
            )

            predicted_class = result["predicted_class"]
            confidence = result["confidence"]
            probabilities = result["probabilities"]

            display_name = predicted_class.replace("_", " ").title()

            st.markdown(
                f"""
                <div class="result-box">
                    <div class="result-label">Predicted Category</div>
                    <div class="result-name">{display_name}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

            # Prediction metrics
            result_col1, result_col2 = st.columns(2)

            with result_col1:
                st.metric("Prediction Confidence", f"{confidence:.2f}%")

            with result_col2:
                st.metric("Predicted Class", display_name)

            # Low confidence warning
            if confidence < 50:
                st.warning(
                    "Low confidence prediction. "
                    "Consider uploading a clearer rice leaf image."
                )

            st.markdown("**Disease Description**")
            st.write(DISEASE_INFO[predicted_class])

            # Top 3 predictions
            st.markdown("### Top 3 Predictions")

            top_indices = np.argsort(probabilities)[-3:][::-1]
            prediction_columns = st.columns(3, gap="medium")

            for rank, index in enumerate(top_indices):
                class_name = CLASS_NAMES[index]
                probability = float(probabilities[index] * 100)
                display_class = class_name.replace("_", " ").title()

                with prediction_columns[rank]:
                    with st.container(border=True):
                        st.caption(f"Prediction {rank + 1}")
                        st.markdown(f"**{display_class}**")
                        st.metric("Confidence", f"{probability:.2f}%")
                        st.progress(
                            min(max(probability / 100, 0.0), 1.0)
                        )

    except (UnidentifiedImageError, OSError, ValueError):
        st.session_state.pop("prediction", None)
        st.error(
            "Invalid or unreadable image. "
            "Please upload a valid JPG, JPEG or PNG image."
        )

    except Exception as e:
        st.error(f"Unable to process the uploaded image: {e}")

# Supported Disease Categories
st.divider()
st.markdown("### Supported Disease Categories")

disease_details = [
    ("Healthy", "No visible symptoms of the supported diseases."),
    ("Bacterial Leaf Blight", "Causes yellowing, wilting and drying of leaves."),
    ("Brown Spot", "Fungal disease characterized by brown leaf spots."),
    ("Leaf Blast", "Fungal disease producing lesions on rice leaves."),
    ("Leaf Scald", "Causes scald-like lesions on rice leaves."),
    ("Narrow Brown Spot", "Characterized by narrow brown leaf lesions."),
    ("Neck Blast", "Rice blast affecting the neck region of the panicle."),
    ("Rice Hispa", "Leaf damage caused by rice hispa beetle feeding."),
    ("Sheath Blight", "Fungal disease affecting the leaf sheath."),
    ("Tungro", "Viral disease causing yellow-orange leaves and stunted growth.")
]

col1, col2 = st.columns(2, gap="large")

for index, (name, description) in enumerate(disease_details):
    with col1 if index < 5 else col2:
        with st.container(border=True):
            st.markdown(f"**{index + 1}. {name}**")
            st.caption(description)

# footer
st.markdown(
    """
    <div class="footer">
        Rice Leaf Disease Classification System
    </div>
    """,
    unsafe_allow_html=True
)