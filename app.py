
import os
import io
import torch
import streamlit as st
import numpy as np

from PIL import Image
from torchvision import models, transforms
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

# ------------------------------------------------
# APPLICATION CONFIGURATION
# ------------------------------------------------

st.set_page_config(
    page_title="PathoScan AI",
    page_icon="🔬",
    layout="wide"
)

CLASS_NAMES = ["Non-metastatic", "Metastatic"]

MODEL_PATH = os.environ.get(
    "MODEL_PATH",
    "pathoscan_resnet18_best.pth"
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# ------------------------------------------------
# IMAGE PREPROCESSING
# ------------------------------------------------

transform = transforms.Compose([
    transforms.Resize((96, 96)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# ------------------------------------------------
# LOAD TRAINED MODEL
# ------------------------------------------------

@st.cache_resource
def load_model():

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model checkpoint not found: {MODEL_PATH}"
        )

    model = models.resnet18(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, 2)

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=False
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(DEVICE)
    model.eval()

    return model


# ------------------------------------------------
# PREDICTION AND GRAD-CAM
# ------------------------------------------------

def analyze_image(image, model):

    image = image.convert("RGB")

    image_tensor = transform(image)
    input_tensor = image_tensor.unsqueeze(0).to(DEVICE)

    with torch.inference_mode():
        output = model(input_tensor)
        probabilities = torch.softmax(output, dim=1)[0]
        predicted_class = probabilities.argmax().item()

    target_layers = [model.layer4[-1]]

    cam = GradCAM(
        model=model,
        target_layers=target_layers
    )

    targets = [ClassifierOutputTarget(predicted_class)]

    try:
        with torch.enable_grad():
            grayscale_cam = cam(
                input_tensor=input_tensor,
                targets=targets
            )[0]
    finally:
        cam.activations_and_grads.release()

    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])

    rgb_image = image_tensor.permute(1, 2, 0).numpy()
    rgb_image = np.clip(rgb_image * std + mean, 0, 1)

    heatmap_overlay = show_cam_on_image(
        rgb_image,
        grayscale_cam,
        use_rgb=True
    )

    return {
        "prediction": CLASS_NAMES[predicted_class],
        "confidence": float(probabilities[predicted_class].item()),
        "original": rgb_image,
        "heatmap": grayscale_cam,
        "overlay": heatmap_overlay
    }


# ------------------------------------------------
# USER INTERFACE
# ------------------------------------------------

st.title("🔬 PathoScan AI")

st.subheader("AI-Assisted Histopathological Image Analysis")

st.write(
    "A deep-learning research prototype for classifying "
    "PCam-style lymph-node histopathology patches."
)

st.info(
    "Upload one H&E histopathology image patch. "
    "The system resizes it to 96 × 96 pixels."
)

uploaded_file = st.file_uploader(
    "Upload Histopathology Image",
    type=["png", "jpg", "jpeg", "tif", "tiff"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    col1, col2 = st.columns(2)

    with col1:
        st.image(
            image,
            caption="Uploaded Histopathology Image",
            use_container_width=True
        )

    if st.button("Analyze Image", type="primary"):

        with st.spinner("Analyzing histopathology image..."):

            try:
                model = load_model()
                result = analyze_image(image, model)

                st.success("Analysis completed!")

                st.divider()
                st.subheader("Prediction Results")

                st.metric(
                    "Predicted Class",
                    result["prediction"]
                )

                st.metric(
                    "Model Confidence",
                    f"{result['confidence'] * 100:.2f}%"
                )

                st.subheader("Grad-CAM Explainability")

                col1, col2 = st.columns(2)

                with col1:
                    st.image(
                        result["original"],
                        caption="Processed Original Image",
                        use_container_width=True
                    )

                with col2:
                    st.image(
                        result["overlay"],
                        caption="Grad-CAM Heatmap Overlay",
                        use_container_width=True
                    )

                report = f"""
PATHOSCAN AI - ANALYSIS REPORT

Prediction: {result['prediction']}
Model confidence: {result['confidence'] * 100:.2f}%

Model: ResNet18
Dataset: PatchCamelyon (PCam)
Task: Lymph-node metastasis patch classification

IMPORTANT:
This is a research prototype.
The result is not a clinical diagnosis.
The confidence score is not a calibrated probability.
Grad-CAM is an approximate model explanation.
"""

                st.download_button(
                    "Download Analysis Report",
                    data=report,
                    file_name="PathoScan_AI_Report.txt",
                    mime="text/plain"
                )

                st.warning(
                    "Research use only. This system has not been "
                    "validated for clinical diagnosis."
                )

            except Exception as e:
                st.error(f"Analysis error: {e}")

st.divider()

st.caption(
    "PathoScan AI | Biomedical Science Research Project"
)
