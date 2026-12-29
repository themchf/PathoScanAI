
import os
import torch
import streamlit as st
import numpy as np

from PIL import Image
from torchvision import models, transforms
from huggingface_hub import hf_hub_download
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

# ---------------------------------------
# CONFIGURATION
# ---------------------------------------

st.set_page_config(
    page_title="PathoScan AI",
    page_icon="🔬",
    layout="wide"
)

REPO_ID = "themkf/PathoScanAI"
MODEL_FILENAME = "pathoscan_resnet18_best.pth"

DEVICE = torch.device("cpu")

CLASS_NAMES = ["Non-metastatic", "Metastatic"]

# ---------------------------------------
# IMAGE PREPROCESSING
# ---------------------------------------

transform = transforms.Compose([
    transforms.Resize((96, 96)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# ---------------------------------------
# LOAD MODEL FROM HUGGING FACE
# ---------------------------------------

@st.cache_resource
def load_model():

    model_path = hf_hub_download(
        repo_id=REPO_ID,
        filename=MODEL_FILENAME
    )

    model = models.resnet18(weights=None)
    model.fc = torch.nn.Linear(
        model.fc.in_features, 2
    )

    try:
        checkpoint = torch.load(
            model_path,
            map_location=DEVICE,
            weights_only=True
        )
    except TypeError:
        checkpoint = torch.load(
            model_path,
            map_location=DEVICE
        )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.to(DEVICE)
    model.eval()

    return model

# ---------------------------------------
# IMAGE ANALYSIS
# ---------------------------------------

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

    targets = [
        ClassifierOutputTarget(predicted_class)
    ]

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

    rgb_image = image_tensor.permute(
        1, 2, 0
    ).numpy()

    rgb_image = np.clip(
        rgb_image * std + mean, 0, 1
    )

    overlay = show_cam_on_image(
        rgb_image,
        grayscale_cam,
        use_rgb=True
    )

    return {
        "prediction": CLASS_NAMES[predicted_class],
        "confidence": float(
            probabilities[predicted_class].item()
        ),
        "probabilities": probabilities.cpu().numpy(),
        "original": rgb_image,
        "heatmap": grayscale_cam,
        "overlay": overlay
    }

# ---------------------------------------
# USER INTERFACE
# ---------------------------------------

st.title("🔬 PathoScan AI")

st.subheader(
    "AI-Assisted Histopathological Image Analysis"
)

st.markdown("""
A deep-learning research prototype using ResNet18
to classify PCam-style lymph-node histopathology patches.
""")

st.info(
    "Upload an H&E histopathology image patch "
    "for AI-assisted analysis."
)

uploaded_file = st.file_uploader(
    "Upload Histopathology Image",
    type=["png", "jpg", "jpeg", "tif", "tiff"]
)

if uploaded_file:

    image = Image.open(uploaded_file).convert("RGB")

    st.subheader("Uploaded Image")
    st.image(image, use_container_width=True)

    if st.button("Analyze Image", type="primary"):

        try:
            with st.spinner("Loading model and analyzing image..."):

                model = load_model()
                result = analyze_image(image, model)

            st.success("Analysis completed!")

            st.divider()
            st.header("Analysis Results")

            col1, col2 = st.columns(2)

            with col1:
                st.metric(
                    "Predicted Class",
                    result["prediction"]
                )

            with col2:
                st.metric(
                    "Model Confidence",
                    f"{result['confidence'] * 100:.2f}%"
                )

            st.subheader("Class Probabilities")

            for name, probability in zip(
                CLASS_NAMES,
                result["probabilities"]
            ):
                st.write(
                    f"{name}: {probability * 100:.2f}%"
                )
                st.progress(float(probability))

            st.divider()
            st.header("Grad-CAM Explainability")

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
                    caption="Grad-CAM Overlay",
                    use_container_width=True
                )

            report = f"""
PATHOSCAN AI - ANALYSIS REPORT

Prediction: {result['prediction']}
Model confidence: {result['confidence'] * 100:.2f}%

Model architecture: ResNet18
Dataset: PatchCamelyon (PCam)
Classification task: Lymph-node metastasis patches

IMPORTANT:
Research prototype only.
Not a clinical diagnosis.
Confidence is not a calibrated probability.
Grad-CAM is an approximate model explanation.
"""

            st.download_button(
                "Download Analysis Report",
                data=report,
                file_name="PathoScan_AI_Report.txt",
                mime="text/plain"
            )

            st.warning(
                "This research prototype is not validated "
                "for clinical diagnosis."
            )

        except Exception as error:
            st.error(f"Analysis failed: {error}")

st.divider()

st.caption(
    "PathoScan AI | Biomedical Science Research Project"
)
